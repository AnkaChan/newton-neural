"""Fused FP32 energies and first derivatives; each output row is one energy term."""

import warp as wp

from ..geometry.warp_distance import triangle_closest_point
from .contact import contact_potential
from .friction import friction_work
from .elasticity import stretching, stretching_damping, bending, hinge_angle

# Keep the first-derivative arithmetic in float32 without implicit contraction.
wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.kernel
def sum_gradients(gradients: wp.array2d[wp.vec3], force: wp.array[wp.vec3], out: wp.array[wp.vec3]):
    i = wp.tid()
    value = wp.vec3(0.0)
    for term in range(gradients.shape[0]):
        value += gradients[term, i]
    if force.shape[0] > 0:
        value -= force[i]
    out[i] = value


@wp.kernel
def weighted_gradients(gradients: wp.array2d[wp.vec3], weights: wp.array2d[float],
                       node_ids: wp.array[wp.int64], out: wp.array[wp.vec3]):
    i = wp.tid()
    row = int(0)
    if node_ids.shape[0] > 0:
        row = int(node_ids[i])
    value = wp.vec3(0.0)
    for term in range(gradients.shape[0]):
        value += weights[row, term] * gradients[term, i]
    out[i] = value


@wp.func
def vertex_energy(
    i: int,
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float, axis: int,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, body_minimum: float, body_cubic: bool,
    friction: float, epsilon: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_values: bool, compute_gradients: bool,
):
    displacement = x[i] - inertial[i]
    if compute_values:
        values[0, i] = mass[i] * wp.dot(displacement, displacement) / (2.0 * dt * dt)
        values[3, i] = gravity * mass[i] * x[i][axis]
    if compute_gradients:
        gradients[0, i] = mass[i] * displacement / (dt * dt)
        gradient = wp.vec3(0.0)
        gradient[axis] = gravity * mass[i]
        gradients[3, i] = gradient
    if points.shape[0] > 0:
        energy, work = float(0.0), float(0.0)
        contact_gradient, slip_gradient = wp.vec3(0.0), wp.vec3(0.0)
        for shape in range(points.shape[1]):
            normal = normals[i, shape]
            gap = wp.dot(x[i] - points[i, shape], normal)
            value, load = contact_potential(gap, body_radius, body_stiffness, body_minimum, body_cubic)
            energy += value
            contact_gradient -= load * normal
            relative = x[i] - current[i] - body_displacement[i, shape]
            value, gradient = friction_work(relative, normal, friction * load, epsilon)
            work += value
            slip_gradient += gradient
        if compute_values:
            values[4, i] = energy
            values[5, i] = work
        if compute_gradients:
            gradients[4, i] = contact_gradient
            gradients[5, i] = slip_gradient

@wp.func
def stretching_energy(
    f: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    faces: wp.array2d[wp.int64], dm: wp.array3d[float], area: wp.array[float],
    mu: float, bulk: float, rest_stress: float, slope: float, damping: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_values: bool, compute_gradients: bool,
):
    i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
    value, g1, g2 = stretching(x[j] - x[i], x[k] - x[i],
        dm[f, 0, 0], dm[f, 1, 0], dm[f, 0, 1], dm[f, 1, 1], area[f], mu, bulk, rest_stress, slope,
        compute_values, compute_gradients)
    if compute_values:
        values[1, f] = value
    if compute_gradients:
        wp.atomic_add(gradients, 1, i, -g1 - g2)
        wp.atomic_add(gradients, 1, j, g1)
        wp.atomic_add(gradients, 1, k, g2)
    if damping > 0.0:
        # damping = tri_kd / timestep. The edge changes come from the vertex displacements of this step.
        moved = x[i] - current[i]
        value, g1, g2 = stretching_damping(x[j] - x[i], x[k] - x[i],
            x[j] - current[j] - moved, x[k] - current[k] - moved,
            dm[f, 0, 0], dm[f, 1, 0], dm[f, 0, 1], dm[f, 1, 1], area[f] * damping,
            compute_values, compute_gradients)
        if compute_values:
            values[8, f] = value
        if compute_gradients:
            wp.atomic_add(gradients, 8, i, -g1 - g2)
            wp.atomic_add(gradients, 8, j, g1)
            wp.atomic_add(gradients, 8, k, g2)


@wp.func
def bending_energy(
    h: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], hinges: wp.array2d[wp.int64], weight: wp.array[float],
    damping: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_values: bool, compute_gradients: bool,
):
    i, j, k, l = hinges[h, 0], hinges[h, 1], hinges[h, 2], hinges[h, 3]
    value, gi, gj, gk, gl = bending(x[i], x[j], x[k], x[l], weight[h], 0.0, compute_values, compute_gradients)
    if compute_values:
        values[2, h] = value
    if compute_gradients:
        wp.atomic_add(gradients, 2, i, gi)
        wp.atomic_add(gradients, 2, j, gj)
        wp.atomic_add(gradients, 2, k, gk)
        wp.atomic_add(gradients, 2, l, gl)
    if damping > 0.0:
        # damping = edge_kd / (edge_ke * timestep): weight[h] * damping = rest edge length * edge_kd / timestep.
        valid, start = hinge_angle(current[i], current[j], current[k], current[l], 1.0e-6)
        if valid:
            value, gi, gj, gk, gl = bending(x[i], x[j], x[k], x[l], weight[h] * damping, start,
                                            compute_values, compute_gradients)
            if compute_values:
                values[9, h] = value
            if compute_gradients:
                wp.atomic_add(gradients, 9, i, gi)
                wp.atomic_add(gradients, 9, j, gj)
                wp.atomic_add(gradients, 9, k, gk)
                wp.atomic_add(gradients, 9, l, gl)


@wp.func
def cloth_energy(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int64], edges: wp.array2d[wp.int64],
    vertices: wp.array[wp.int64], face_ids: wp.array[wp.int64],
    first_edges: wp.array[wp.int64], second_edges: wp.array[wp.int64],
    radius: float, stiffness: float, cubic: bool, friction: float, epsilon: float, edge_epsilon: float,
    directed_edges: bool,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_values: bool, compute_gradients: bool,
):
    ids = wp.vec4i(0)
    weights = wp.vec4(0.0)
    separation = wp.vec3(0.0)
    vertex_triangle = pair < vertex_count
    if vertex_triangle:
        if vertices[pair] < 0:
            return
        face = face_ids[pair]
        ids = wp.vec4i(int(vertices[pair]), int(faces[face, 0]), int(faces[face, 1]), int(faces[face, 2]))
        a, b, c, point = x[ids[1]], x[ids[2]], x[ids[3]], x[ids[0]]
        lower, upper = wp.min(a, wp.min(b, c)), wp.max(a, wp.max(b, c))
        magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(point)), wp.max(wp.max(wp.abs(lower)), wp.max(wp.abs(upper)))))
        # Pad the FP32 lower bound; close pairs still use the original geometry.
        cutoff = radius + 40.0 * wp.max(1.e-6, 4.76837158203125e-7 * magnitude)
        gap = wp.max(wp.max(lower - point, point - upper), wp.vec3(0.0))
        if wp.dot(gap, gap) > cutoff * cutoff:
            return
        ab, ac = b - a, c - a
        axis = wp.cross(ab, ac)
        axis_squared = wp.length_sq(axis)
        edge_squared = wp.max(wp.length_sq(ab), wp.max(wp.length_sq(ac), wp.length_sq(c - b)))
        # Endpoint intervals stay conservative even when the cross product is rounded.
        point_axis = wp.dot(point - a, axis)
        b_axis, c_axis = wp.dot(ab, axis), wp.dot(ac, axis)
        lower_axis = wp.min(0.0, wp.min(b_axis, c_axis))
        upper_axis = wp.max(0.0, wp.max(b_axis, c_axis))
        separation_axis = wp.max(0.0, wp.max(lower_axis - point_axis, point_axis - upper_axis))
        if axis_squared > 1.e-6 * edge_squared * edge_squared and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
            return
        closest, bary = triangle_closest_point(x[ids[1]], x[ids[2]], x[ids[3]], x[ids[0]])
        weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
        separation = x[ids[0]] - closest
    else:
        row = pair - vertex_count
        first, second = first_edges[row], second_edges[row]
        if first < 0:
            return
        ids = wp.vec4i(int(edges[first, 0]), int(edges[first, 1]), int(edges[second, 0]), int(edges[second, 1]))
        a, b, c, d = x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]]
        lower1, upper1 = wp.min(a, b), wp.max(a, b)
        lower2, upper2 = wp.min(c, d), wp.max(c, d)
        magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(lower1)), wp.max(wp.abs(upper1))))
        magnitude = wp.max(magnitude, wp.max(wp.max(wp.abs(lower2)), wp.max(wp.abs(upper2))))
        cutoff = radius + 40.0 * wp.max(1.e-6, 4.76837158203125e-7 * magnitude)
        gap = wp.max(wp.max(lower1 - upper2, lower2 - upper1), wp.vec3(0.0))
        if wp.dot(gap, gap) > cutoff * cutoff:
            return
        ab, cd = b - a, d - c
        axis = wp.cross(ab, cd)
        axis_squared = wp.length_sq(axis)
        b_axis = wp.dot(ab, axis)
        c_axis, d_axis = wp.dot(c - a, axis), wp.dot(d - a, axis)
        separation_axis = wp.max(0.0, wp.max(wp.min(0.0, b_axis) - wp.max(c_axis, d_axis),
                                            wp.min(c_axis, d_axis) - wp.max(0.0, b_axis)))
        if axis_squared > 1.e-8 * wp.length_sq(ab) * wp.length_sq(cd) and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
            return
        parameters = wp.closest_point_edge_edge(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], edge_epsilon)
        s, t = parameters[0], parameters[1]
        weights = wp.vec4(1.0 - s, s, t - 1.0, -t)
        first_point = x[ids[0]] + s * (x[ids[1]] - x[ids[0]])
        second_point = x[ids[2]] + t * (x[ids[3]] - x[ids[2]])
        separation = first_point - second_point
    distance = wp.length(separation)
    if not wp.isfinite(distance):
        if compute_values:
            wp.atomic_add(values, 6, pair % values.shape[1], distance)
        return
    if distance >= radius:
        return
    value, load = contact_potential(distance, radius, stiffness, wp.min(1.0e-5, radius / 4.0), cubic)
    # A directed list holds each edge-edge pair twice and adds its value twice. An undirected record
    # stands for both, so the reported energies stay the same.
    weight = float(1.0)
    if not vertex_triangle and not directed_edges:
        weight = 2.0
    if compute_values:
        wp.atomic_add(values, 6, pair % values.shape[1], weight * value)
    # Unsigned zero-gap cloth pairs have no defined normal; body planes do.
    if distance == 0.0:
        load = 0.0
    normal = wp.vec3(0.0)
    if distance > 0.0:
        normal = separation / distance
    relative = wp.vec3(0.0)
    for corner in range(4):
        relative += weights[corner] * (x[ids[corner]] - current[ids[corner]])
    work, slip_gradient = friction_work(relative, normal, friction * load, epsilon)
    if compute_values:
        wp.atomic_add(values, 7, pair % values.shape[1], weight * work)
    if compute_gradients:
        for corner in range(4):
            # A directed EE record differentiates only its source edge; an undirected one both edges.
            if vertex_triangle or corner < 2 or not directed_edges:
                wp.atomic_add(gradients, 6, ids[corner], -weights[corner] * load * normal)
                wp.atomic_add(gradients, 7, ids[corner], weights[corner] * slip_gradient)


def _physical_energy(compute_values, compute_gradients):
    """Specialize output work without duplicating the physical formulas."""
    @wp.kernel(grid_stride=False, module="unique", module_options={"fuse_fp": False, "enable_backward": False})
    def compute(
        x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
        mass: wp.array[float], faces: wp.array2d[wp.int64], dm: wp.array3d[float], area: wp.array[float],
        hinges: wp.array2d[wp.int64], bending_weight: wp.array[float], edges: wp.array2d[wp.int64],
        vertices: wp.array[wp.int64], face_ids: wp.array[wp.int64],
        first_edges: wp.array[wp.int64], second_edges: wp.array[wp.int64],
        points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
        dt: float, gravity: float, axis: int, mu: float, bulk: float,
        rest_stress: float, slope: float, tri_damping: float, bend_damping: float, body_radius: float, body_stiffness: float, body_minimum: float,
        body_cubic: bool, cloth_radius: float, cloth_stiffness: float, cloth_cubic: bool,
        body_friction: float, cloth_friction: float, epsilon: float, edge_epsilon: float, directed_edges: bool,
        pair_counts: wp.array[int], stride: int,
        values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    ):
        vertex_count, edge_count = vertices.shape[0], first_edges.shape[0]
        if pair_counts.shape[0] > 0:
            vertex_count = int(pair_counts[0])
            edge_count = int(pair_counts[1])
        count = wp.max(x.shape[0], wp.max(faces.shape[0], hinges.shape[0]))
        if cloth_stiffness != 0.0:
            count = wp.max(count, vertex_count + edge_count)
        index = wp.tid()
        while index < count:
            if index < x.shape[0]:
                vertex_energy(index, x, inertial, current, mass, dt, gravity, axis, points, body_displacement, normals,
                              body_radius, body_stiffness, body_minimum, body_cubic, body_friction, epsilon,
                              values, gradients, wp.static(compute_values), wp.static(compute_gradients))
            if index < faces.shape[0]:
                stretching_energy(index, x, current, faces, dm, area, mu, bulk, rest_stress, slope, tri_damping,
                                  values, gradients, wp.static(compute_values), wp.static(compute_gradients))
            if index < hinges.shape[0]:
                bending_energy(index, x, current, hinges, bending_weight, bend_damping, values, gradients,
                               wp.static(compute_values), wp.static(compute_gradients))
            if cloth_stiffness != 0.0 and index < vertex_count + edge_count:
                cloth_energy(index, vertex_count, x, current, faces, edges, vertices, face_ids, first_edges, second_edges,
                             cloth_radius, cloth_stiffness, cloth_cubic, cloth_friction, epsilon, edge_epsilon,
                             directed_edges, values, gradients, wp.static(compute_values), wp.static(compute_gradients))
            index += stride
    return compute


physical_energy = _physical_energy(True, True)
physical_gradient = _physical_energy(False, True)
physical_values = _physical_energy(True, False)


@wp.struct
class EnergyTrajectory:
    count: int
    dt: float
    epsilon: float
    x: wp.array[wp.vec3]
    inertial: wp.array[wp.vec3]
    current: wp.array[wp.vec3]
    mass: wp.array[float]
    faces: wp.array2d[wp.int64]
    dm: wp.array3d[float]
    area: wp.array[float]
    hinges: wp.array2d[wp.int64]
    bending_weight: wp.array[float]
    edges: wp.array2d[wp.int64]
    vertices: wp.array[wp.int64]
    face_ids: wp.array[wp.int64]
    first_edges: wp.array[wp.int64]
    second_edges: wp.array[wp.int64]
    points: wp.array2d[wp.vec3]
    body_displacement: wp.array2d[wp.vec3]
    normals: wp.array2d[wp.vec3]
    mu: float
    bulk: float
    rest_stress: float
    slope: float
    tri_damping: float
    bend_damping: float
    body_friction: float
    cloth_friction: float
    body_k: float
    cloth_k: float
    values: wp.array2d[float]
    gradients: wp.array2d[wp.vec3]


@wp.kernel
def physical_energy_batch(
    trajectories: wp.array[EnergyTrajectory],
    gravity: float, axis: int,
    body_radius: float, body_minimum: float, body_cubic: bool, cloth_radius: float, cloth_cubic: bool,
    edge_epsilon: float,
):
    row, index = wp.tid()
    if index >= trajectories[row].count:
        return
    t = trajectories[row]
    if index < t.x.shape[0]:
        vertex_energy(index, t.x, t.inertial, t.current, t.mass, t.dt, gravity, axis,
                      t.points, t.body_displacement, t.normals, body_radius, t.body_k, body_minimum,
                      body_cubic, t.body_friction, t.epsilon, t.values, t.gradients, True, True)
    if index < t.faces.shape[0]:
        stretching_energy(index, t.x, t.current, t.faces, t.dm, t.area, t.mu, t.bulk,
                          t.rest_stress, t.slope, t.tri_damping, t.values, t.gradients, True, True)
    if index < t.hinges.shape[0]:
        bending_energy(index, t.x, t.current, t.hinges, t.bending_weight, t.bend_damping,
                       t.values, t.gradients, True, True)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        cloth_energy(index, t.vertices.shape[0], t.x, t.current, t.faces, t.edges, t.vertices,
                     t.face_ids, t.first_edges, t.second_edges, cloth_radius, t.cloth_k,
                     cloth_cubic, t.cloth_friction, t.epsilon, edge_epsilon, True, t.values, t.gradients, True, True)
