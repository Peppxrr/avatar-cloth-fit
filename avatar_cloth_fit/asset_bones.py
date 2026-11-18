"""Keep a garment's own bones (straps, strings, PhysBone chains) on its clothing armature.

Clothing often arrives weighted to its asset armature: hips/leg bones like
the avatar's plus chains that exist only on the asset. Create Clothing
Armature copies the avatar armature (the skeleton VRCFury merges onto). Asset
bones that correspond to avatar bones (``engine.rig_links``) hand their
weights to the avatar groups; weighted asset-only chains are copied onto the
new armature, so their weights keep working.

A garment reshaped after import no longer sits where its asset bones were.
Copied bones therefore follow the garment: per bone, the weighted best-fit
similarity transform from a reference shape (the asset's own mesh with the
same topology, else the garment's backup or Basis key) to the garment's
current rest shape. Missing strap groups can be copied from that asset mesh.

The avatar and asset armatures are only read. Meshes are changed only inside
the caller's transactions, and bones are only added to the new copy.
"""
from collections import OrderedDict
from contextlib import contextmanager
import bpy
import numpy as np
from .engine import group_referenced, rig_links

WEIGHT_EPSILON = 1e-6
BACKUP_SUFFIX = ' [Cloth Fit Backup]'
# Edit bone settings copied with a grafted bone (when the Blender version has them).
BONE_SETTINGS = ('use_deform', 'use_inherit_rotation', 'inherit_scale', 'use_local_location', 'use_relative_parent',
                 'use_envelope_multiply', 'envelope_distance', 'envelope_weight', 'head_radius', 'tail_radius',
                 'bbone_segments', 'bbone_x', 'bbone_z', 'bbone_mapping_mode')


def source_for(target, avatar, explicit):
    """The armature a mesh's extra bones come from: the chosen one, else the
    non-avatar armature that currently deforms it; None without either."""
    for rig in (explicit, target):
        if rig is not None and rig.type == 'ARMATURE' and rig != avatar:
            return rig
    return None


def correspondence(avatar, asset):
    """Asset bone name -> avatar bone name.

    Deform bones use ``rig_links`` (same name, normalized name, humanoid role);
    other asset bones only match an avatar bone with the same name.
    """
    mapping, _ = rig_links(avatar, asset)
    mapping = dict(mapping)
    for bone in asset.data.bones:
        if bone.name not in mapping and avatar.data.bones.get(bone.name):
            mapping[bone.name] = bone.name
    return mapping


# ------------------------------------------------------------------ mesh data
def group_peaks(obj):
    """Largest weight of each vertex group on any vertex."""
    names = {g.index: g.name for g in obj.vertex_groups}
    peak = {}
    for vertex in obj.data.vertices:
        for assignment in vertex.groups:
            name = names.get(assignment.group)
            if name is not None and assignment.weight > peak.get(name, 0.):
                peak[name] = assignment.weight
    return peak


def group_weights(obj, names):
    """Dense weights of the named vertex groups (missing groups are omitted)."""
    wanted = {g.index: g.name for g in obj.vertex_groups if g.name in names}
    result = {name: np.zeros(len(obj.data.vertices)) for name in wanted.values()}
    if wanted:
        for vertex in obj.data.vertices:
            for assignment in vertex.groups:
                name = wanted.get(assignment.group)
                if name is not None:
                    result[name][vertex.index] = assignment.weight
    return result


def _key_co(key):
    values = np.empty(len(key.data) * 3)
    key.data.foreach_get('co', values)
    return values.reshape(-1, 3)


def _world(obj, local):
    matrix = np.array(obj.matrix_world)
    return local @ matrix[:3, :3].T + matrix[:3, 3]


def rest_shape(obj, basis=False):
    """World-space rest coordinates without modifiers: the shape-key mix the
    user sees (relative keys, values, vertex-group masks), or the reference
    key with ``basis``."""
    mesh = obj.data
    keys = mesh.shape_keys
    if keys is None:
        local = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get('co', local)
        return _world(obj, local.reshape(-1, 3))
    local = _key_co(keys.reference_key)
    blocks = keys.key_blocks
    if basis or not keys.use_relative:
        return _world(obj, local)
    if obj.show_only_shape_key:
        active = blocks[obj.active_shape_key_index] if 0 <= obj.active_shape_key_index < len(blocks) else None
        return _world(obj, _key_co(active) if active is not None and not active.mute else local)
    masks = group_weights(obj, {k.vertex_group for k in blocks if k.vertex_group})
    mix = local.copy()
    for key in blocks:
        if key == keys.reference_key or key.mute or key.value == 0.:
            continue
        factor = np.full(len(local), key.value)
        if key.vertex_group:
            factor *= masks.get(key.vertex_group, np.zeros(len(local)))
        mix += (_key_co(key) - _key_co(key.relative_key)) * factor[:, None]
    return _world(obj, mix)


def same_topology(a, b):
    """Same vertex count, faces and face corners (vertex indices correspond)."""
    da, db = a.data, b.data
    if (len(da.vertices), len(da.edges), len(da.polygons), len(da.loops)) != \
            (len(db.vertices), len(db.edges), len(db.polygons), len(db.loops)):
        return False
    corners = [np.empty(len(da.loops), dtype=np.int64) for _ in range(2)]
    da.loops.foreach_get('vertex_index', corners[0])
    db.loops.foreach_get('vertex_index', corners[1])
    return bool(np.array_equal(*corners))


def _deformed_by(obj, rig):
    return obj.parent == rig or any(m.type == 'ARMATURE' and m.object == rig for m in obj.modifiers)


def reference_mesh(obj, rig, exclude=()):
    """The asset's own mesh for ``obj``: deformed by ``rig`` with the same
    topology (deterministic by name), or None."""
    for other in sorted(bpy.data.objects, key=lambda o: o.name):
        if (other.type == 'MESH' and other != obj and other not in exclude and BACKUP_SUFFIX not in other.name
                and _deformed_by(other, rig) and same_topology(obj, other)):
            return other
    return None


def is_reference(obj, rig, meshes):
    """``obj`` is the asset's own copy of one of ``meshes`` (e.g. an imported
    FBX mesh left selected), not clothing to rebind."""
    return (rig is not None and obj.type == 'MESH' and _deformed_by(obj, rig)
            and any(other != obj and same_topology(obj, other) for other in meshes))


# --------------------------------------------------------------- group edits
def transfer_group(obj, name, into, touched):
    """Move group ``name``'s weights to ``into``: rename when ``into`` does not
    exist yet, else add them. A group a modifier mask or shape key uses stays
    (copied, not renamed). Returns 'renamed' or 'merged'."""
    groups = obj.vertex_groups
    group = groups[name]
    referenced = group_referenced(obj, name)
    if groups.get(into) is None and not referenced:
        group.name = into
        if group.name == into:
            return 'renamed'
        group.name = name  # Blender made the name unique (an attribute uses it); merge instead.
    receiver = groups.get(into) or groups.new(name=into)
    buckets = {}
    for vertex in obj.data.vertices:
        for assignment in vertex.groups:
            if assignment.group == group.index and assignment.weight > 0.:
                buckets.setdefault(assignment.weight, []).append(vertex.index)
    for weight, indices in buckets.items():
        receiver.add(indices, weight, 'ADD')
        touched.update(indices)
    if not referenced:
        groups.remove(group)
    return 'merged'


def normalize(obj, touched, deform, priority=()):
    """Bring deform totals above 1 back to 1 on ``touched`` vertices and on
    vertices weighted to a ``priority`` (clothing-only) group.

    Locked groups keep their weights; priority groups keep theirs while they
    fit (they deformed these vertices on the asset armature); the other
    unlocked deform groups share what is left. Returns the vertex count changed.
    """
    groups = obj.vertex_groups
    deform_groups = {g.index for g in groups if g.name in deform}
    locked = {g.index for g in groups if g.lock_weight}
    first = {g.index for g in groups if g.name in priority} - locked
    vertices = obj.data.vertices
    candidates = set(touched or ())
    if first:
        candidates.update(v.index for v in vertices if any(a.group in first and a.weight > 0. for a in v.groups))
    changed = 0
    touched = touched or set()
    for index in sorted(candidates):
        row = [a for a in vertices[index].groups if a.group in deform_groups and a.weight > 0.]
        total = sum(a.weight for a in row)
        if total <= 1. + WEIGHT_EPSILON:
            continue
        available = 1. - sum(a.weight for a in row if a.group in locked)
        if available <= 0.:
            continue
        top = [a for a in row if a.group in first]
        rest = [a for a in row if a.group not in first and a.group not in locked]
        top_sum = sum(a.weight for a in top)
        rest_sum = sum(a.weight for a in rest)
        if index not in touched and rest_sum <= 0.:
            continue  # Only the asset's own weights: as they were (Blender normalizes them).
        if top_sum >= available:
            for a in top:
                a.weight *= available / top_sum
            for a in rest:
                a.weight = 0.
        elif rest_sum > 0.:
            for a in rest:
                a.weight *= (available - top_sum) / rest_sum
        changed += 1
    return changed


# -------------------------------------------------------------------- plans
class AssetPlan:
    """Bones taken from one asset armature for the meshes it deforms."""
    def __init__(self, rig, meshes, mapping):
        self.rig, self.meshes, self.mapping = rig, meshes, mapping
        self.references = {}  # clothing mesh -> asset mesh with the same topology (or None)
        self.bones = []       # asset-only bones to copy, parents first
        self.parents = {}     # copied root -> avatar bone its asset parent maps to (or None)
        self.names = {}       # asset bone -> bone name on the clothing armature


class Extras:
    """Asset-bone decisions for one Create Clothing Armature run."""
    def __init__(self, keep):
        self.keep = keep
        self.plans = []
        self.sources = {}
        self.merged = {}
        self.copied = {}
        self.touched = {}
        self.required = set()
        self.rest_offsets = {}
        self.grafted = OrderedDict()
        self.relocation = {}
        self.normalized = {}
        self.warnings = []

    def move(self, obj, name, into, kind):
        """Merge (or rename) one group unless it or its receiver is locked."""
        rows = self.merged.setdefault(obj.name, {})
        group, receiver = obj.vertex_groups.get(name), obj.vertex_groups.get(into)
        if group is None:
            return
        if group.lock_weight or (receiver is not None and receiver.lock_weight):
            rows[name] = {'into': into, 'mode': 'locked, not merged', 'kind': kind}
            return
        mode = transfer_group(obj, name, into, self.touched.setdefault(obj, set()))
        rows[name] = {'into': into, 'mode': mode, 'kind': kind}

    def leave(self, obj, name, into, mode, kind):
        if obj.vertex_groups.get(name):
            self.merged.setdefault(obj.name, {})[name] = {'into': into, 'mode': mode, 'kind': kind}

    def priority(self):
        return {plan.names.get(name, name) for plan in self.plans for name in plan.bones}

    def report(self):
        return {'keep_asset_bones': self.keep, 'asset_armatures': self.sources,
                'grafted_bones': dict(self.grafted), 'merged_asset_groups': self.merged,
                'copied_asset_weights': self.copied, 'relocation': self.relocation,
                'normalized_vertices': self.normalized, 'asset_rest_offsets': self.rest_offsets,
                'asset_bone_warnings': self.warnings}


def _depth(bone):
    return len(bone.parent_recursive)


def _copy_missing(extras, obj, reference, bones, mapping):
    """Give ``obj`` the asset-only weights its asset mesh has but it lacks."""
    names = [b.name for b in bones if b.use_deform and b.name not in mapping and obj.vertex_groups.get(b.name) is None]
    weights = {name: values for name, values in group_weights(reference, set(names)).items() if values.max() > 0.}
    touched = extras.touched.setdefault(obj, set())
    received = set()
    for name in sorted(weights):
        group = obj.vertex_groups.new(name=name)
        values = weights[name]
        for value in np.unique(values[values > 0.]):
            indices = np.flatnonzero(values == value).tolist()
            group.add(indices, float(value), 'REPLACE')
            received.update(indices)
    if weights:
        touched.update(received)
        extras.copied[obj.name] = {'from': reference.name, 'groups': sorted(weights), 'vertices': len(received)}


def prepare(meshes, sources, bound, avatar, threshold, keep):
    """Merge asset groups that correspond to avatar bones and choose the
    asset-only bones to copy. Changes the meshes' vertex groups, so call it
    inside their transactions.

    Corresponding groups merge only on meshes the asset armature deforms (or
    no armature: ``bound``); on other meshes they are leftovers next to the
    fitted avatar groups and stay. Missing asset-only groups are copied from
    the asset's own mesh by vertex index. An asset-only deform bone is copied
    when its weight reaches ``threshold`` on some vertex, with the asset-only
    ancestors that keep its chain. A lighter one merges into its nearest
    copied or corresponding ancestor unless it or the receiving group is
    locked (then it is copied). With ``keep`` off nothing is copied and
    asset-only weights merge into the nearest corresponding ancestor.
    """
    extras = Extras(keep)
    by_rig = OrderedDict()
    for obj, rig, deformed in zip(meshes, sources, bound):
        extras.sources[obj.name] = rig.name if rig else None
        if rig is not None:
            by_rig.setdefault(rig, []).append((obj, deformed))
    for rig, rows in by_rig.items():
        objs = [obj for obj, _ in rows]
        bound_objs = [obj for obj, deformed in rows if deformed]
        mapping = correspondence(avatar, rig)
        plan = AssetPlan(rig, objs, mapping)
        bones = rig.data.bones
        offsets = [(avatar.matrix_world @ avatar.data.bones[into].head_local
                    - rig.matrix_world @ bones[name].head_local).length
                   for name, into in mapping.items() if bones[name].use_deform]
        extras.rest_offsets[rig.name] = round(max(offsets), 6) if offsets else None
        for obj, deformed in rows:
            for name in [g.name for g in obj.vertex_groups]:
                into = mapping.get(name)
                if into and into != name:
                    if deformed:
                        extras.move(obj, name, into, 'corresponding avatar bone')
                    else:
                        extras.leave(obj, name, into, 'left: the clothing is not deformed by this armature',
                                     'corresponding avatar bone')
        for obj in objs:
            plan.references[obj] = reference_mesh(obj, rig, exclude=meshes)
            if keep and plan.references[obj] is not None:
                _copy_missing(extras, obj, plan.references[obj], bones, mapping)
        peak = {}
        for obj in objs:
            for name, value in group_peaks(obj).items():
                bone = bones.get(name)
                if bone is not None and bone.use_deform and name not in mapping and value > 0.:
                    peak[name] = max(peak.get(name, 0.), value)

        def locked(name):
            return any(obj.vertex_groups.get(name) and obj.vertex_groups[name].lock_weight for obj in objs)

        def receiver(name, kept):
            parent = bones[name].parent
            while parent is not None and parent.name not in kept and parent.name not in mapping:
                parent = parent.parent
            return parent.name if parent is not None else None

        seeds = {name for name, value in peak.items() if value >= threshold} if keep else set()
        while True:
            kept = set()
            for name in seeds:
                bone = bones[name]
                while bone is not None and bone.name not in mapping and bone.name not in kept:
                    kept.add(bone.name)
                    bone = bone.parent
            receivers = {name: receiver(name, kept) for name in peak if name not in kept}
            blocked = {name for name, into in receivers.items()
                       if into is None or locked(name) or locked(mapping.get(into, into))} if keep else set()
            if not blocked:
                break
            seeds |= blocked
        kind = 'light weight, into parent' if keep else 'asset bone dropped, into parent'
        for name, into in sorted(receivers.items()):
            for obj in objs:
                if into is None:
                    extras.leave(obj, name, None, 'no bone', kind)
                elif obj in bound_objs:
                    extras.move(obj, name, mapping.get(into, into), kind)
                else:
                    extras.leave(obj, name, mapping.get(into, into),
                                 'left: the clothing is not deformed by this armature', kind)
        plan.bones = sorted(kept, key=lambda name: (_depth(bones[name]), name))
        for name in plan.bones:
            parent = bones[name].parent
            if parent is None or parent.name not in kept:
                plan.parents[name] = mapping.get(parent.name) if parent is not None else None
                if plan.parents[name]:
                    extras.required.add(plan.parents[name])
        if plan.bones:
            extras.plans.append(plan)
    return extras


# ---------------------------------------------------------------- relocation
def similarity(before, after, weights):
    """Weighted best-fit ``after ~ s R before + t`` (Umeyama). Translation
    only for fewer than 3 weighted points, a collinear spread or an
    implausible scale. Returns (4x4 matrix, rotation, method)."""
    w = weights / weights.sum()
    centre_b, centre_a = w @ before, w @ after
    b, a = before - centre_b, after - centre_a
    variance = float(w @ (b * b).sum(axis=1))
    rotation, scale, method = np.eye(3), 1., 'translation'
    if np.count_nonzero(weights > 0.) >= 3 and variance > 1e-14:
        u, singular, vt = np.linalg.svd((a * w[:, None]).T @ b)
        d = np.diag([1., 1., -1. if np.linalg.det(u @ vt) < 0. else 1.])
        candidate = float((singular * np.diag(d)).sum()) / variance
        if singular[0] > 0. and singular[1] > 1e-4 * singular[0] and .25 < candidate < 4.:
            rotation, scale, method = u @ d @ vt, candidate, 'similarity'
    matrix = np.eye(4)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = centre_a - scale * rotation @ centre_b
    return matrix, rotation, method


def _before_shape(obj):
    """The garment's shape before reshaping when no asset mesh matches."""
    backup = getattr(obj, 'acf_backup', None)
    if backup is not None and backup.type == 'MESH' and same_topology(obj, backup):
        return rest_shape(backup), 'backup ' + backup.name
    if obj.data.shape_keys is not None:
        return rest_shape(obj, basis=True), 'Basis key'
    return None, None


def relocations(plan, extras):
    """World transforms moving each planned bone from where the asset rig has
    it to where the garment is now: {asset bone: (4x4, rotation)}."""
    names = set(plan.bones)
    samples = {name: [] for name in plan.bones}
    labels = []
    for obj in plan.meshes:
        reference = plan.references.get(obj)
        after = rest_shape(obj)
        if reference is not None:
            before, weights_from, label = rest_shape(reference), reference, 'asset mesh ' + reference.name
        else:
            before, label = _before_shape(obj)
            weights_from = obj
        labels.append(label)
        if before is None:
            extras.relocation[obj.name] = {'reference': None}
            continue
        weights = group_weights(weights_from, names)
        used = 0
        for name, values in weights.items():
            chosen = np.flatnonzero(values > 0.)
            if len(chosen):
                samples[name].append((before[chosen], after[chosen], values[chosen]))
                used += 1
        extras.relocation[obj.name] = {'reference': label, 'bones_with_vertices': used}
    bones = plan.rig.data.bones
    found = {}
    for name, rows in samples.items():
        if rows:
            before = np.concatenate([r[0] for r in rows])
            after = np.concatenate([r[1] for r in rows])
            weights = np.concatenate([r[2] for r in rows])
            found[name] = similarity(before, after, weights)
    if not found:
        if not any(labels):
            extras.warnings.append(f'{plan.rig.name}: no asset mesh, backup or Basis key matches the clothing; '
                                   'copied bones keep the asset positions')
        return {}
    result = {}
    for name in plan.bones:
        if name in found:
            result[name] = found[name] + (name,)
            continue
        # Chain roots and unweighted bones follow their nearest weighted
        # descendant (breadth first, by name), else their nearest ancestor.
        queue, source = sorted(c.name for c in bones[name].children), None
        while queue and source is None:
            child = queue.pop(0)
            if child in found:
                source = child
            else:
                queue += sorted(c.name for c in bones[child].children)
        parent = bones[name].parent
        while source is None and parent is not None:
            source = parent.name if parent.name in found else None
            parent = parent.parent
        if source is not None:
            result[name] = found[source] + (source,)
    return result


# -------------------------------------------------------------------- graft
@contextmanager
def edit_mode(context, rig):
    """Edit ``rig``'s bones; restore Object Mode, selection and active object."""
    view_layer = context.view_layer
    active = view_layer.objects.active
    selected = [o for o in view_layer.objects if o.select_get()]
    for obj in selected:
        obj.select_set(False)
    view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        yield rig.data.edit_bones
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
        rig.select_set(False)
        for obj in selected:
            obj.select_set(True)
        view_layer.objects.active = active


def _unique(name, suffix, taken):
    if name not in taken:
        return name
    base = f'{name}_{suffix}'[:59]
    candidate, number = base, 1
    while candidate in taken:
        candidate = f'{base}.{number:03d}'
        number += 1
    return candidate


def _same(a, b):
    return all(np.abs(np.array(x) - np.array(y)).max() <= 1e-5 for x, y in zip(a, b))


def graft(context, created, avatar, extras):
    """Copy the planned asset bones into ``created`` (never into the avatar).

    Bones follow the reshaped garment (``relocations``); a connected child
    starts at its parent's new tail. A copied root goes under the avatar bone
    its asset parent corresponds to, else an avatar bone named like that
    parent, else the nearest kept bone by head distance (ties by name). Names
    never clash with avatar bones; a clashing bone gets the asset armature's
    name as a suffix and its group follows. The same bone from two asset
    armatures with an identical rest pose is shared.
    """
    if not extras.plans:
        return
    kept = {b.name: created.matrix_world @ b.head_local for b in created.data.bones}
    taken = set(avatar.data.bones.keys()) | set(kept)
    shared, jobs = {}, []
    for plan in extras.plans:
        asset_world = np.array(plan.rig.matrix_world)
        moves = relocations(plan, extras)
        rests = {}
        for name in plan.bones:
            bone = plan.rig.data.bones[name]
            head = asset_world @ np.array([*bone.head_local, 1.])
            tail = asset_world @ np.array([*bone.tail_local, 1.])
            axis = asset_world[:3, :3] @ np.array(bone.matrix_local.to_3x3().col[2])
            move = moves.get(name)
            if move is not None:
                matrix, rotation = move[0], move[1]
                head, tail, axis = matrix @ head, matrix @ tail, rotation @ axis
            head, tail = head[:3], tail[:3]
            parent_bone = bone.parent
            if bone.use_connect and parent_bone is not None and parent_bone.name in rests:
                head = rests[parent_bone.name][1].copy()
            rests[name] = (head, tail, axis / max(np.linalg.norm(axis), 1e-12))
            if parent_bone is not None and parent_bone.name in plan.names:
                parent = plan.names[parent_bone.name]
            else:
                parent = plan.parents.get(name)
                if parent not in kept:
                    parent = parent_bone.name if parent_bone is not None and parent_bone.name in kept else None
                if parent is None and kept:
                    parent = min(kept, key=lambda k: (float(np.linalg.norm(np.array(kept[k]) - head)), k))
            previous = shared.get(name)
            if previous and previous[1] == parent and _same(previous[0], rests[name]):
                plan.names[name] = name
                continue
            final = _unique(name, plan.rig.name, taken)
            taken.add(final)
            plan.names[name] = final
            shared[final] = (rests[name], parent)
            jobs.append((plan, bone, final, parent, rests[name]))
            row = {'parent': parent, 'source_armature': plan.rig.name, 'source_bone': name}
            if move is not None:
                original = (asset_world @ np.array([*bone.head_local, 1.]))[:3]
                row.update({'relocated_by': round(float(np.linalg.norm(head - original)), 6),
                            'relocation': move[2], 'relocation_from_bone': move[3]})
            extras.grafted[final] = row
    inverse = np.array(created.matrix_world.inverted())
    with edit_mode(context, created) as edit_bones:
        for plan, bone, final, parent, (head, tail, axis) in jobs:
            edit = edit_bones.new(final)
            edit.head = (inverse @ np.array([*head, 1.]))[:3]
            edit.tail = (inverse @ np.array([*tail, 1.]))[:3]
            edit.align_roll(inverse[:3, :3] @ axis)
            for setting in BONE_SETTINGS:
                if hasattr(bone, setting) and hasattr(edit, setting):
                    setattr(edit, setting, getattr(bone, setting))
            if parent is not None:
                edit.parent = edit_bones[parent]
                edit.use_connect = bool(bone.use_connect and bone.parent is not None
                                        and plan.names.get(bone.parent.name) == parent)
    missing = [job[2] for job in jobs if job[2] not in created.data.bones]
    if missing:
        raise ValueError(f'Could not copy clothing bones {", ".join(missing[:6])} (zero length?)')
    for plan in extras.plans:
        for name, final in plan.names.items():
            if name == final:
                continue
            for obj in plan.meshes:
                if obj.vertex_groups.get(name):
                    mode = transfer_group(obj, name, final, extras.touched.setdefault(obj, set()))
                    extras.merged.setdefault(obj.name, {})[name] = {'into': final, 'mode': mode,
                                                                    'kind': 'renamed clothing bone'}
                for row in extras.merged.get(obj.name, {}).values():
                    if row['into'] == name and row['kind'] != 'renamed clothing bone':
                        row['into'] = final
