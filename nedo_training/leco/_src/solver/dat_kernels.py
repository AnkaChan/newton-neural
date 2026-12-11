# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
import torch
import warp as wp

from ..geometry.collision_kernels import _warp_stream

from .dat_separators import (
    create_edge_edge_division_plane_closest_pt,
    create_vertex_triangle_division_plane_closest_pt,
    planar_truncation_t,
)

wp.set_module_options({"enable_backward": False})


@wp.kernel
def scale_gradient(gradient: wp.array[wp.vec3], scales: wp.array[float], out: wp.array[wp.vec3]):
    i = wp.tid()
    out[i] = scales[i] * gradient[i]


@wp.func
def _truncate_vertex_triangle(
    pair: int,
    reference: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    faces: wp.array2d[wp.int64],
    vertex_ids: wp.array[wp.int64],
    face_ids: wp.array[wp.int64],
    gamma: float,
    fractions: wp.array[float],
):
    vertex = vertex_ids[pair]
    if vertex < 0:
        return
    face = face_ids[pair]
    a, b, c = faces[face, 0], faces[face, 1], faces[face, 2]
    valid, normal, plane, epsilon = create_vertex_triangle_division_plane_closest_pt(
        reference[vertex], displacement[vertex],
        reference[a], displacement[a],
        reference[b], displacement[b],
        reference[c], displacement[c],
    )
    if valid:
        t = planar_truncation_t(reference[vertex], displacement[vertex], normal, plane, gamma, epsilon)
        if t < 1.0:
            wp.atomic_min(fractions, vertex, t)
        t = planar_truncation_t(reference[a], displacement[a], -normal, plane, gamma, epsilon)
        if t < 1.0:
            wp.atomic_min(fractions, a, t)
        t = planar_truncation_t(reference[b], displacement[b], -normal, plane, gamma, epsilon)
        if t < 1.0:
            wp.atomic_min(fractions, b, t)
        t = planar_truncation_t(reference[c], displacement[c], -normal, plane, gamma, epsilon)
        if t < 1.0:
            wp.atomic_min(fractions, c, t)


@wp.func
def _truncate_edge_edge(
    pair: int,
    reference: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    edges: wp.array2d[wp.int64],
    first_ids: wp.array[wp.int64],
    second_ids: wp.array[wp.int64],
    gamma: float,
    fractions: wp.array[float],
):
    first, second = first_ids[pair], second_ids[pair]
    if first < 0:
        return
    a, b = edges[first, 0], edges[first, 1]
    c, d = edges[second, 0], edges[second, 1]
    valid, normal, plane, epsilon = create_edge_edge_division_plane_closest_pt(
        reference[a], displacement[a],
        reference[b], displacement[b],
        reference[c], displacement[c],
        reference[d], displacement[d],
    )
    if valid:
        t = planar_truncation_t(reference[a], displacement[a], normal, plane, gamma, epsilon)
        if t < 1.0:
            wp.atomic_min(fractions, a, t)
        t = planar_truncation_t(reference[b], displacement[b], normal, plane, gamma, epsilon)
        if t < 1.0:
            wp.atomic_min(fractions, b, t)
        t = planar_truncation_t(reference[c], displacement[c], -normal, plane, gamma, epsilon)
        if t < 1.0:
            wp.atomic_min(fractions, c, t)
        t = planar_truncation_t(reference[d], displacement[d], -normal, plane, gamma, epsilon)
        if t < 1.0:
            wp.atomic_min(fractions, d, t)


def _planar_kernel(vertex_triangle):
    """Read the active candidate count on the GPU; storage may be larger."""
    @wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
    def truncate(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                 primitives: wp.array2d[wp.int64], first: wp.array[wp.int64], second: wp.array[wp.int64],
                 pair_counts: wp.array[int], stride: int, gamma: float, fractions: wp.array[float]):
        count = first.shape[0]
        if pair_counts.shape[0] > 0:
            count = int(pair_counts[wp.static(0 if vertex_triangle else 1)])
        pair = wp.tid()
        while pair < count:
            if wp.static(vertex_triangle):
                _truncate_vertex_triangle(pair, origin, displacement, primitives, first, second, gamma, fractions)
            else:
                _truncate_edge_edge(pair, origin, displacement, primitives, first, second, gamma, fractions)
            pair += stride
    return truncate


_vertex_triangle_kernel = _planar_kernel(True)
_edge_edge_kernel = _planar_kernel(False)


def _launch_planar(origin, displacement, faces, edges, pairs, gamma, fractions, cache, pair_counts=None):
    common = [cache.array("origin", origin, wp.vec3), cache.array("displacement", displacement, wp.vec3)]
    output = cache.array("fractions", fractions)
    if pair_counts is None:
        pair_counts = origin.new_empty(0, dtype=torch.int32)
    counts = cache.array("pair_counts", pair_counts)
    for kind, kernel, primitives, first, second in (
        ("vt", _vertex_triangle_kernel, faces, pairs.vertex_ids, pairs.face_ids),
        ("ee", _edge_edge_kernel, edges, pairs.first_edge_ids, pairs.second_edge_ids),
    ):
        if first.numel():
            stride = min(first.numel(), cache.max_blocks * 256) if cache.max_blocks else first.numel()
            cache.launch(kernel, stride, inputs=common + [
                cache.array(kind + "_primitives", primitives),
                cache.array(kind + "_first", first), cache.array(kind + "_second", second),
                counts, stride, gamma, output])



@wp.kernel
def _apply_truncation(
    reference: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    fractions: wp.array[float],
    max_displacement: float,
    positions: wp.array[wp.vec3],
    scales: wp.array[float],
    refresh_radius: float, vertices_per_mesh: int, refresh: wp.array[wp.int32],
):
    i = wp.tid()
    t = fractions[i]
    particle_displacement = displacement[i] * t
    length = wp.length(particle_displacement)
    if length > max_displacement:
        particle_displacement = particle_displacement * max_displacement / length
        t = t * max_displacement / length
    positions[i] = reference[i] + particle_displacement
    scales[i] = t
    if t < fractions[i] or wp.length(positions[i] - reference[i]) >= refresh_radius:
        wp.atomic_max(refresh, i // vertices_per_mesh, 1)



@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _apply_incremental(
    reference: wp.array[wp.vec3], current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3], fractions: wp.array[float], radius: float,
    positions: wp.array[wp.vec3], scales: wp.array[float],
    refresh_radius: float, vertices_per_mesh: int, refresh: wp.array[wp.int32],
):
    i = wp.tid()
    t = fractions[i]
    point = current[i]
    planar = point + displacement[i] * t
    direction = planar - point
    offset = point - reference[i]
    a = wp.dot(direction, direction)
    b = 2.0 * wp.dot(offset, direction)
    c = wp.dot(offset, offset) - radius * radius
    budget = float(1.0)
    if wp.length(offset + direction) > radius and a > 0.0:
        discriminant = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
        # Avoid subtracting nearly equal values for short outward updates.
        root = float(0.0)
        if b >= 0.0:
            root = -2.0 * c / wp.max(b + discriminant, 1.0e-30)
        else:
            root = (-b + discriminant) / wp.max(2.0 * a, 1.0e-30)
        budget = wp.clamp(root, 0.0, 1.0)
    positions[i] = point + direction * budget
    scales[i] = wp.clamp(t * budget, 0.0, 1.0)
    if budget < 1.0 or wp.length(positions[i] - reference[i]) >= refresh_radius:
        wp.atomic_max(refresh, i // vertices_per_mesh, 1)


def _launch_projection(reference, origin, displacement, fractions, radius,
                       positions, scales, refresh, vertices_per_mesh, incremental, cache):
    inputs = [cache.array("reference", reference, wp.vec3)]
    if incremental:
        inputs.append(cache.array("origin", origin, wp.vec3))
    inputs.extend([cache.array("displacement", displacement, wp.vec3), cache.array("fractions", fractions),
                   radius, cache.array("positions", positions, wp.vec3), cache.array("scales", scales),
                   radius * (1 - 1e-6), vertices_per_mesh, cache.array("refresh", refresh)])
    cache.launch(_apply_incremental if incremental else _apply_truncation, len(reference), inputs)



@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _initialize_projection(proposed: wp.array[wp.vec3], origin: wp.array[wp.vec3],
                           displacement: wp.array[wp.vec3], fractions: wp.array[float],
                           refresh: wp.array[wp.int32], vertices_per_mesh: int):
    i = wp.tid()
    displacement[i] = proposed[i] - origin[i]
    fractions[i] = 1.0
    if i % vertices_per_mesh == 0:
        refresh[i // vertices_per_mesh] = 0


@torch.no_grad()
def project_positions(reference, origin, proposed, faces, edges, pairs, gamma, radius,
                      *, vertices_per_mesh, incremental, cache, pair_counts=None):
    """Initialize all scratch data in one launch, then constrain the proposal."""
    wp.init()
    displacement = torch.empty_like(origin, memory_format=torch.contiguous_format)
    positions = torch.empty_like(origin, memory_format=torch.contiguous_format)
    fractions, scales = origin.new_empty(len(origin)), origin.new_empty(len(origin))
    refresh = torch.empty(len(origin) // vertices_per_mesh, device=origin.device, dtype=torch.int32)
    stream = _warp_stream(origin.device)
    with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
        cache.launch(_initialize_projection, len(origin), [
            cache.array("proposed", proposed, wp.vec3), cache.array("origin", origin, wp.vec3),
            cache.array("displacement", displacement, wp.vec3), cache.array("fractions", fractions),
            cache.array("refresh", refresh), vertices_per_mesh])
        _launch_planar(origin, displacement, faces, edges, pairs, gamma, fractions, cache, pair_counts)
        _launch_projection(reference, origin, displacement, fractions, radius,
                           positions, scales, refresh, vertices_per_mesh, incremental, cache)
    return positions, scales, refresh
