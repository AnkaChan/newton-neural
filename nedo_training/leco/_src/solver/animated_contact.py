"""Reverse vertex/face and edge/edge forces supplement nearest-body contact."""

import torch
import warp as wp

from ..geometry.body_contact import _triangle_projection
from ..geometry.collision_kernels import _from_torch, _warp_stream
from .contact import contact_potential
from .friction import friction_work


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _pressure(
    current: wp.array[wp.vec3], target: wp.array[wp.vec3], previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int64], edges: wp.array2d[wp.int64],
    vertices: wp.array[wp.int64], face_ids: wp.array[wp.int64],
    first_edges: wp.array[wp.int64], second_edges: wp.array[wp.int64],
    cloth_vertices: int, radius: float, stiffness: float, friction: float, smoothing: float, edge_epsilon: float,
    values: wp.array[float], gradient: wp.array[wp.vec3],
):
    pair = wp.tid()
    ids = wp.vec4i(0)
    weights = wp.vec4(0.0)
    separation = wp.vec3d(0.0)
    if pair < vertices.shape[0]:
        face = face_ids[pair]
        ids = wp.vec4i(int(vertices[pair]), int(faces[face, 0]), int(faces[face, 1]), int(faces[face, 2]))
        relative, bary, _normal = _triangle_projection(
            wp.vec3d(current[ids[0]]), wp.vec3d(current[ids[1]]),
            wp.vec3d(current[ids[2]]), wp.vec3d(current[ids[3]]))
        weights = wp.vec4(1.0, -float(bary[0]), -float(bary[1]), -float(bary[2]))
        separation = relative
    else:
        row = pair - vertices.shape[0]
        first, second = first_edges[row], second_edges[row]
        ids = wp.vec4i(int(edges[first, 0]), int(edges[first, 1]), int(edges[second, 0]), int(edges[second, 1]))
        parameters = wp.closest_point_edge_edge(
            current[ids[0]], current[ids[1]], current[ids[2]], current[ids[3]], edge_epsilon)
        s, t = parameters[0], parameters[1]
        weights = wp.vec4(1.0 - s, s, t - 1.0, -t)
        separation = (wp.vec3d(current[ids[0]]) - wp.vec3d(current[ids[2]])
                      + wp.float64(s) * wp.vec3d(current[ids[1]] - current[ids[0]])
                      - wp.float64(t) * wp.vec3d(current[ids[3]] - current[ids[2]]))
    distance = wp.length(separation)
    if distance <= wp.float64(1.0e-12):
        return
    normal = separation / distance
    motion = wp.vec3d(0.0)
    for corner in range(4):
        motion += wp.float64(weights[corner]) * wp.vec3d(target[ids[corner]] - current[ids[corner]])
    gap = float(distance + wp.dot(motion, normal))
    value, load = contact_potential(gap, radius, stiffness, 1.0e-5, True)
    _, actual_load = contact_potential(float(distance), radius, stiffness, 1.0e-5, True)
    slip = wp.vec3(0.0)
    for corner in range(4):
        slip += weights[corner] * (current[ids[corner]] - previous[ids[corner]])
    work, slip_gradient = friction_work(slip, wp.vec3(normal), friction * actual_load, smoothing)
    values[pair] = value + work
    for corner in range(4):
        if ids[corner] < cloth_vertices:
            wp.atomic_add(gradient, ids[corner], weights[corner] * (slip_gradient - load * wp.vec3(normal)))


@torch.no_grad()
def target_pressure(joint, cloth, body, body_target, stiffness, *, previous=None, radius=None, friction=0.0):
    model, pairs = joint.model, joint.cross_pairs
    current = torch.cat((cloth, body))
    target = torch.cat((cloth, body_target))
    previous = current if previous is None else previous
    radius = model.config.body_contact_radius if radius is None else radius
    count = len(pairs.vertex_ids) + len(pairs.first_edge_ids)
    values = cloth.new_zeros(count)
    gradient = torch.zeros_like(cloth)
    if count:
        with wp.ScopedStream(_warp_stream(cloth.device)):
            wp.launch(_pressure, count, inputs=[
                _from_torch(current, dtype=wp.vec3), _from_torch(target, dtype=wp.vec3),
                _from_torch(previous, dtype=wp.vec3),
                _from_torch(model.faces), _from_torch(model.edges),
                *[_from_torch(getattr(pairs, key)) for key in (
                    "vertex_ids", "face_ids", "first_edge_ids", "second_edge_ids")],
                len(cloth), radius, stiffness, friction,
                model.config.friction_smoothing_velocity * model.config.timestep, model.config.edge_parallel_epsilon,
                _from_torch(values), _from_torch(gradient, dtype=wp.vec3)])
    return values.sum(), gradient
