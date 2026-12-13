"""Explicit garment part roles and shared detached hardware attachments."""
import re
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

SURFACE, BELT, HARDWARE = 0, 1, 2
_METAL_WORDS = re.compile(r'(?:^|[\s_.-])(?:metal|metallic|chrome|steel|brass|iron|copper|aluminium|aluminum|titanium|gold|silver|buttons?|buckle|rivet|rings?)(?:$|[\s_.-])')


def metal_material(material):
    if material is None:
        return False
    label = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', material.name).lower()
    if _METAL_WORDS.search(label):
        return True
    if not material.use_nodes or not material.node_tree:
        return False
    # Only a direct, constant metallic surface is evidence. Linked textures,
    # mixed shaders and unused metallic nodes must not classify fabric as metal.
    output = next((n for n in material.node_tree.nodes
                   if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if output is None or not output.inputs['Surface'].is_linked:
        return False
    shader = output.inputs['Surface'].links[0].from_node
    if shader.type != 'BSDF_PRINCIPLED':
        return False
    metallic = shader.inputs.get('Metallic')
    return metallic is not None and not metallic.is_linked and metallic.default_value >= .5


def classified_parts(obj, auto_hardware):
    components = islands(obj.data)
    values = roles(obj)
    component_id = np.empty(len(obj.data.vertices), dtype=np.int32)
    for index, component in enumerate(components):
        component_id[component] = index
    materials = [set() for _ in components]
    set_ids = obj.data.attributes.get(obj.get('acf_set_piece_attribute', ''))
    set_areas = None
    if set_ids:
        # A shared fitting surface must not turn a shiny garment into a rigid
        # attachment to another garment. This filter applies only to set proxies;
        # the established single-mesh weighting behavior remains unchanged.
        obj.data.calc_loop_triangles()
        tri = np.array([tuple(t.vertices) for t in obj.data.loop_triangles], dtype=np.int64)
        xyz = np.array([tuple(v.co) for v in obj.data.vertices])
        area = .5 * np.linalg.norm(np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]]), axis=1)
        set_areas = np.bincount(component_id[tri[:, 0]], area, minlength=len(components))
        piece = np.empty(len(obj.data.vertices), dtype=np.int32)
        set_ids.data.foreach_get('value', piece)
        maximum = {int(p): max((set_areas[k] for k, c in enumerate(components) if piece[c[0]] == p), default=0.)
                   for p in np.unique(piece)}
    for face in obj.data.polygons:
        materials[component_id[face.vertices[0]]].add(face.material_index)
    # A material the main fabric uses is not metal evidence (imports often give
    # every material, fabric and straps included, Metallic 1).
    fabric = materials[max(range(len(components)), key=lambda k: len(components[k]))] if components else set()
    belts, hardware = [], []
    for index, component in enumerate(components):
        automatic = (auto_hardware and materials[index] and
                     all(slot < len(obj.data.materials) and slot not in fabric
                         and metal_material(obj.data.materials[slot]) for slot in materials[index]))
        if automatic and set_areas is not None:
            automatic = (set_areas[index] < .15 * maximum[int(piece[component[0]])] and
                         np.ptp(xyz[component], axis=0).max(initial=0.) < .08 * obj['acf_set_body_size'])
        if np.any(values[component] == BELT):
            belts.append(component)
        elif np.any(values[component] == HARDWARE) or automatic:
            hardware.append(component)
    return belts, hardware


HOST_SAMPLES = 64


def attachment_hosts(xyz, triangles, labels, islands, size=None, fallback=False):
    """The one fabric part each accessory island is attached to.

    Fabric is every triangle that touches no accessory; a part is a label of
    ``labels``. Parts in contact compete (closest vertex within a quarter of
    the reach of the overall closest contact; the reach is half the
    accessory's size), so a long fitting belongs to the panel it touches.
    Among them the host has the smallest mean distance from the accessory's
    vertices plus distance from its center, each capped at the reach. The
    fabric a buckle, ring or eyelet is threaded on passes through its middle,
    so a buckle on a strap
    belongs to the strap, not to the pants beneath it, even where vertices of
    its back bar lie nearer the pants (binding vertex by vertex split such
    buckles between strap and pants). Returns, per island, (host label, host fabric
    triangles) or None when no fabric is within reach.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    islands = [np.asarray(members, dtype=np.int64) for members in islands]
    accessory = np.zeros(len(xyz), dtype=bool)
    for members in islands:
        accessory[members] = True
    fabric = triangles[~np.any(accessory[triangles], axis=1)] if len(triangles) else triangles
    if not len(fabric) or not islands:
        return [None] * len(islands)
    if size is None:
        size = float(np.ptp(xyz, axis=0).max())
    size = max(size, 1e-9)
    fabric_label = np.asarray(labels)[fabric[:, 0]]
    tree = BVHTree.FromPolygons(xyz.tolist(), fabric.tolist(), all_triangles=True)

    def score(points, reach):
        total, touched, closest = {}, {}, {}
        for point in points.tolist():
            nearest = {}
            for _, _, face, distance in tree.find_nearest_range(Vector(point), reach):
                part = int(fabric_label[face])
                if distance < nearest.get(part, reach):
                    nearest[part] = distance
            for part, distance in nearest.items():
                total[part] = total.get(part, 0.) + distance - reach
                touched[part] = touched.get(part, 0) + 1
                closest[part] = min(closest.get(part, reach), distance)
        return total, touched, closest

    result = []
    for members in islands:
        points = xyz[members]
        reach = .5 * float(np.linalg.norm(np.ptp(points, axis=0))) + 1e-4 * size
        sample = points
        if len(points) > HOST_SAMPLES:
            # Evenly spread samples: farthest-point order from the first vertex.
            chosen = [0]
            gap = np.linalg.norm(points - points[0], axis=1)
            for _ in range(HOST_SAMPLES - 1):
                chosen.append(int(np.argmax(gap)))
                gap = np.minimum(gap, np.linalg.norm(points - points[chosen[-1]], axis=1))
            sample = points[chosen]
        total, touched, closest = score(sample, reach)
        if not total and len(sample) < len(points):
            total, touched, closest = score(points, reach)
        if total:
            # Only parts in contact compete: a long fitting touching one panel
            # belongs to it, not to a panel its middle happens to lie over.
            contact = min(closest.values()) + .25 * reach
            center = score(points.mean(axis=0)[None], reach)[0]
            count = max(touched.values())
            # Mean capped distance plus the center's (capped) distance.
            total = {part: value / count + center.get(part, 0.) for part, value in total.items()
                     if closest[part] <= contact}
        if not total and fallback:
            nearest = min((tree.find_nearest(Vector(point)) for point in xyz[members].tolist()),
                          key=lambda hit: hit[3] if hit[0] is not None else np.inf)
            if nearest[0] is not None:
                total[int(fabric_label[nearest[2]])], touched[int(fabric_label[nearest[2]])] = 0., 0
        if not total:
            result.append(None)
            continue
        # Uncovered samples count as reach (the subtracted baseline); ties
        # prefer more covered samples, then the lower label (deterministic).
        host = min(total, key=lambda part: (total[part], -touched[part], part))
        result.append((host, fabric[fabric_label == host]))
    return result


def correct_rigid_shape(obj, correction, auto_hardware=True):
    """A rigid rest-fit correction is a shared translation, never a bend.

    The mean stays within the existing per-vertex displacement bound. Flexible
    belts and ordinary fabric retain the solver's independent corrections.
    """
    _, hardware = classified_parts(obj, auto_hardware)
    for component in hardware:
        correction[component] = correction[component].mean(axis=0)


def islands(mesh):
    adjacency = [[] for _ in mesh.vertices]
    for edge in mesh.edges:
        a, b = edge.vertices
        adjacency[a].append(b)
        adjacency[b].append(a)
    result = []
    seen = set()
    for start in range(len(adjacency)):
        if start in seen:
            continue
        seen.add(start)
        todo, component = [start], []
        while todo:
            vertex = todo.pop()
            component.append(vertex)
            for neighbor in adjacency[vertex]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    todo.append(neighbor)
        result.append(np.array(component, dtype=np.int32))
    return result


def roles(obj):
    result = np.zeros(len(obj.data.vertices), dtype=np.int32)
    name = obj.get('acf_part_attribute')
    attr = obj.data.attributes.get(name) if name else None
    if attr and attr.domain == 'POINT' and attr.data_type == 'INT':
        attr.data.foreach_get('value', result)
    return result


def mark(obj, selected, role):
    values = roles(obj)
    selected = set(selected)
    count = 0
    for component in islands(obj.data):
        if any(int(i) in selected for i in component):
            values[component] = role
            count += 1
    if not count:
        raise ValueError('Select vertices on the belt or hardware first')
    name = obj.get('acf_part_attribute')
    attr = obj.data.attributes.get(name) if name else None
    if attr is None or attr.domain != 'POINT' or attr.data_type != 'INT':
        name, suffix = 'acf_part_role', 1
        while name in obj.data.attributes or name in obj.vertex_groups:
            name = f'acf_part_role.{suffix:03d}'
            suffix += 1
        attr = obj.data.attributes.new(name=name, type='INT', domain='POINT')
    if attr is None:
        raise ValueError('Mark garment parts in Object Mode')
    attr.data.foreach_set('value', values)
    obj['acf_part_attribute'] = attr.name
    obj.data.update()
    return count


def constraints(obj, xyz, dense, names, protected_names,
                auto_hardware=True, influence_limit=4, strap_radius=.01, *,
                smooth_belts=True, hanging=()):
    """Smooth marked flexible belts; give hardware a shared fabric anchor.

    Exact custom/locked weights take priority. Uniform protected mixtures can
    share an attachment; varying protected assignments cannot. Shared blended
    weights follow the fabric contact, but linear skinning may squash hardware.
    Hardware sits on one part (``attachment_hosts``); hardware welded into it
    (sharing vertex positions with it) takes that part's weights point by point.
    Material names are only a hint; users can explicitly mark any linked part.
    Set smooth_belts=False to refresh hardware from refined fabric weights
    without applying another belt-smoothing pass or returning belt pins.
    Parts with a ``hanging`` vertex (``hanging_pieces``) keep their chain
    weights and are left out.
    """
    belts, hardware = classified_parts(obj, auto_hardware)
    if len(hanging):
        held = np.zeros(len(xyz), dtype=bool)
        held[np.fromiter(hanging, dtype=np.int64)] = True
        belts = [c for c in belts if not held[c].any()]
        hardware = [c for c in hardware if not held[c].any()]
    protected = np.zeros_like(dense)
    group_to_bone = {g.index: names.index(g.name) for g in obj.vertex_groups if g.name in protected_names and g.name in names}
    for vertex in obj.data.vertices:
        for assignment in vertex.groups:
            if assignment.group in group_to_bone:
                protected[vertex.index, group_to_bone[assignment.group]] = assignment.weight
    free = np.array([name not in protected_names for name in names])
    result = {}
    stats = {'belt_islands': 0, 'attached_hardware_islands': 0,
             'blended_hardware_islands': 0, 'embedded_hardware_islands': 0, 'skipped_protected_hardware': 0,
             'skipped_unattached_hardware': 0, 'skipped_belts': 0,
             'constrained_vertices': 0}

    def normalized_row(target, index):
        row = protected[index].copy()
        if row.sum() > 1. + 1e-5:
            raise ValueError(f'Protected clothing weights exceed 1 at vertex {index}')
        remaining = max(0., 1. - row.sum())
        if remaining < 1e-5:
            return row
        target = np.maximum(target, 0.) * free
        slots = max(1, influence_limit - int(np.count_nonzero(row > 1e-8)))
        target[np.argsort(-target)[slots:]] = 0.
        if target.sum() < 1e-12:
            return None
        return row + target * (remaining / target.sum())

    for component in (belts if smooth_belts else ()):
        tree = KDTree(len(component))
        for local_index, index in enumerate(component):
            tree.insert(Vector(xyz[index]), local_index)
        tree.balance()
        source = dense[component].copy()
        skipped = False
        for index in component:
            neighbors = tree.find_range(Vector(xyz[index]), strap_radius * 3)
            neighbor_indices = [i for _, i, _ in neighbors]
            factors = np.array([np.exp(-.5 * (distance / strap_radius) ** 2) for _, _, distance in neighbors])
            target = factors @ source[neighbor_indices] / factors.sum()
            row = normalized_row(target, index)
            if row is None:
                skipped = True
                continue
            dense[index] = row
            result[int(index)] = row
        stats['belt_islands'] += 1
        stats['skipped_belts'] += int(skipped)

    # Attach at the nearest actual contact with the part the hardware sits on
    # (a buckle's strap, not the pants under the strap), not the centroid of a
    # hanging ring or elongated fitting, which can lie over another panel.
    hosts = []
    if hardware:
        obj.data.calc_loop_triangles()
        all_triangles = np.empty(len(obj.data.loop_triangles) * 3, dtype=np.int64)
        obj.data.loop_triangles.foreach_get('vertices', all_triangles)
        labels = np.empty(len(xyz), dtype=np.int64)
        for index, component in enumerate(islands(obj.data)):
            labels[component] = index
        hosts = attachment_hosts(xyz, all_triangles.reshape(-1, 3), labels, hardware, fallback=True)
    trees = {}
    weld = 1e-5 * max(float(np.ptp(xyz, axis=0).max()) if len(xyz) else 1., 1e-9)
    from .geometry import barycentric
    for component, host in zip(hardware, hosts):
        protected_rows = protected[component]
        if np.any(protected_rows != protected_rows[0]):
            stats['skipped_protected_hardware'] += 1
            continue
        contact = None
        hits = []
        if host is not None:
            triangles = host[1]
            if host[0] not in trees:
                trees[host[0]] = BVHTree.FromPolygons(xyz.tolist(), triangles.tolist(), all_triangles=True)
            bvh = trees[host[0]]
            for index in component:
                hit, _, face, distance = bvh.find_nearest(Vector(xyz[index]))
                hits.append((hit, face, distance))
                if hit is not None and (contact is None or (distance, int(index), face) < contact[:3]):
                    contact = (distance, int(index), face, hit)
        if contact is None:
            stats['skipped_unattached_hardware'] += 1
            continue
        # Hardware welded into its fabric (eyelets, grommets, studs sharing
        # vertices with the hole they sit in) follows that fabric point by
        # point: a rigid row on bending fabric opens visible gaps at the weld.
        welded = sum(1 for hit, _, distance in hits if hit is not None and distance <= weld)
        if welded >= 3 and all(hit is not None for hit, _, _ in hits):
            rows = [normalized_row(barycentric(np.array(hit), xyz[triangles[face]]) @ dense[triangles[face]], int(index))
                    for (hit, face, _), index in zip(hits, component)]
            if all(row is not None for row in rows):
                for index, row in zip(component, rows):
                    dense[index] = row
                    result[int(index)] = row
                stats['attached_hardware_islands'] += 1
                stats['embedded_hardware_islands'] += 1
                stats['blended_hardware_islands'] += int(any(np.count_nonzero(row > 1e-8) > 1 for row in rows))
                continue
        tri = triangles[contact[2]]
        target = barycentric(np.array(contact[3]), xyz[tri]) @ dense[tri]
        # Preserve the contact's moving mixture rather than selecting one bone.
        # A shared row prevents varying-weight bends, not affine blend squash.
        row = normalized_row(target, int(component[0]))
        if row is None:
            key = 'skipped_protected_hardware' if np.any(protected_rows > 1e-8) else 'skipped_unattached_hardware'
            stats[key] += 1
            continue
        for index in component:
            dense[index] = row
            result[int(index)] = row
        stats['attached_hardware_islands'] += 1
        stats['blended_hardware_islands'] += int(np.count_nonzero(row > 1e-8) > 1)
    stats['constrained_vertices'] = len(result)
    return result, stats


HANGING_SHARE = .25


def hanging_pieces(obj, names, anchors, label_islands=None):
    """Pieces that hang from clothing-only bones: PhysBone chains, straps, strings.

    ``anchors`` maps each clothing-only bone (index into ``names``) to the
    deform bone its chain hangs from (the nearest ancestor outside the
    clothing-only chains), or None. A piece is a connected island other than
    the largest one with at least ``HANGING_SHARE`` of its weight on
    clothing-only bones. Its chains move it (VRChat PhysBones swing it from
    its anchor), so body weights would only drag it along with the legs: each
    vertex keeps its clothing-only weights and the rest goes to its chain's
    anchor; vertices without chain weights take the piece's anchor (its
    weight-majority one). The rows depend only on the chain weights, so
    fitting again gives the same result. Returns ({vertex: {bone: weight}},
    piece count).
    """
    count = len(obj.data.vertices)
    chain = np.zeros((count, len(names)))
    index_of = {g.index: names.index(g.name) for g in obj.vertex_groups
                if g.name in names and names.index(g.name) in anchors}
    total = np.zeros(count)
    for vertex in obj.data.vertices:
        for assignment in vertex.groups:
            if assignment.weight > 0. and obj.vertex_groups[assignment.group].name in names:
                total[vertex.index] += assignment.weight
                bone = index_of.get(assignment.group)
                if bone is not None:
                    chain[vertex.index, bone] = assignment.weight
    pieces = label_islands if label_islands is not None else islands(obj.data)
    if len(pieces) < 2 or not chain.any():
        return {}, 0
    largest = max(range(len(pieces)), key=lambda k: (len(pieces[k]), -k))
    rows, found = {}, 0
    for number, members in enumerate(pieces):
        members = np.asarray(members)
        if number == largest:
            continue
        share = chain[members].sum()
        if share <= 0. or share < HANGING_SHARE * total[members].sum():
            continue
        votes = {}
        for index in members.tolist():
            for bone in np.flatnonzero(chain[index] > 0.).tolist():
                anchor = anchors.get(bone)
                if anchor is not None:
                    votes[anchor] = votes.get(anchor, 0.) + chain[index, bone]
        if not votes:
            continue
        piece_anchor = min(votes, key=lambda bone: (-votes[bone], bone))
        for index in members.tolist():
            own = chain[index]
            mass = own.sum()
            if mass > 1.:
                own, mass = own / mass, 1.
            row = {int(bone): float(own[bone]) for bone in np.flatnonzero(own > 0.)}
            if 1. - mass > 1e-6:
                strongest = max(row, key=lambda bone: (row[bone], -bone)) if row else None
                anchor = anchors.get(strongest) if strongest is not None else None
                anchor = piece_anchor if anchor is None else anchor
                row[anchor] = row.get(anchor, 0.) + 1. - mass
            rows[int(index)] = row
        found += 1
    return rows, found


def chain_anchors(rig, names, exclusive):
    """Clothing-only bone index -> index of the deform bone its chain hangs
    from (nearest ancestor in ``names`` outside ``exclusive``), or None."""
    result = {}
    for bone in exclusive:
        parent = rig.data.bones[names[bone]].parent
        while parent is not None and (parent.name not in names or names.index(parent.name) in exclusive):
            parent = parent.parent
        result[bone] = names.index(parent.name) if parent is not None else None
    return result


def pin_sparse(rows, candidates, weights, fixed, fixed_values):
    for index, row in rows.items():
        bones = np.flatnonzero(row > 1e-8)
        if len(bones) > weights.shape[1]:
            raise ValueError('Part has more protected bone influences than the solver supports')
        candidates[index] = [int(i) for i in bones] + [int(bones[0])] * (weights.shape[1] - len(bones))
        weights[index] = 0.
        weights[index, :len(bones)] = row[bones]
        fixed[index] = True
        fixed_values[index] = weights[index]
