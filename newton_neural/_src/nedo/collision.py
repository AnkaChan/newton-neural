# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Find particle self-contacts for SolverNeDO with the spatial hash grid of standalone NeDO.

Ported from nedo/collision/hash.py and hash_kernels.py of https://github.com/zhojyu/nedo at
7fdfb8c074c44d8257089f992e37cb431ed58933 (Apache-2.0). The Warp port shares the grid between
the two queries, uses Newton's closest points and filters, and writes directly into its fixed rows.
Each edge queries both directions because the force and truncation kernels read per-edge lists.
"""

from __future__ import annotations

import newton
import warp as wp

from .vbd_access import TriMeshCollisionInfo, binary_search, triangle_closest_point

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _grid_centers_extent(
    x: wp.array[wp.vec3],
    primitives: wp.array2d[int],
    triangles: bool,
    centers: wp.array[wp.vec3],
    extent: wp.array[float],
):
    i = wp.tid()
    # Newton stores the two opposite vertices before the endpoints of a bending edge.
    a = x[primitives[i, 2]]
    if triangles:
        b = x[primitives[i, 0]]
        c = x[primitives[i, 1]]
        low = wp.min(a, wp.min(b, c))
        high = wp.max(a, wp.max(b, c))
    else:
        b = x[primitives[i, 3]]
        low = wp.min(a, b)
        high = wp.max(a, b)
    centers[i] = (low + high) * 0.5
    size = high - low
    wp.atomic_max(extent, 0, wp.max(size[0], wp.max(size[1], size[2])))


@wp.func
def _cell_width(radius: float, extent: float, triangles: bool):
    # Contacting centers differ by at most the radius plus one half-extent per primitive.
    bound = 0.5 * extent if triangles else extent
    return (radius + bound) * 1.001 + 1.0e-6


@wp.func
def _cell(point: wp.vec3, width: float):
    scaled = point / width
    return wp.vec3i(int(wp.floor(scaled[0])), int(wp.floor(scaled[1])), int(wp.floor(scaled[2])))


@wp.func
def _key(cell: wp.vec3i):
    return (cell[0] & 63) + 64 * (cell[1] & 63) + 4096 * (cell[2] & 63)


@wp.kernel
def _grid_keys_histogram(
    centers: wp.array[wp.vec3],
    extent: wp.array[float],
    radius: float,
    triangles: bool,
    keys: wp.array[int],
    order: wp.array[int],
    histogram: wp.array[int],
):
    i = wp.tid()
    key = _key(_cell(centers[i], _cell_width(radius, extent[0], triangles)))
    keys[i] = key
    order[i] = i
    wp.atomic_add(histogram, key, 1)


@wp.func
def _distance(x: wp.array[wp.vec3], a: int, b: int, c: int, d: int, e: int, triangles: bool, epsilon: float):
    if triangles:
        closest, _bary, _feature = triangle_closest_point(x[c], x[d], x[e], x[a])
        return wp.length(x[a] - closest)
    return wp.closest_point_edge_edge(x[a], x[b], x[c], x[d], epsilon)[2]


@wp.kernel
def _query_contacts(
    x: wp.array[wp.vec3],
    rest: wp.array[wp.vec3],
    world: wp.array[int],
    primitives: wp.array2d[int],
    triangles: bool,
    radius: float,
    exclusion: float,
    epsilon: float,
    centers: wp.array[wp.vec3],
    extent: wp.array[float],
    order: wp.array[int],
    offsets: wp.array[int],
    filters: wp.array[int],
    filter_offsets: wp.array[int],
    row_offsets: wp.array[int],
    pairs: wp.array[int],
    counts: wp.array[int],
    min_dist: wp.array[float],
):
    source = wp.tid()
    if triangles:
        a = source
        b = source
        center = x[a]
    else:
        a = primitives[source, 2]
        b = primitives[source, 3]
        center = centers[source]
    cell = _cell(center, _cell_width(radius, extent[0], triangles))
    low = wp.min(x[a], x[b])
    high = wp.max(x[a], x[b])
    start = row_offsets[source]
    capacity = row_offsets[source + 1] - start
    count = int(0)
    nearest = float(radius)

    # The 27 neighboring cells wrap at 64. Distant primitives can hash to the same cell.
    for neighbor in range(27):
        key = _key(cell + wp.vec3i(neighbor % 3 - 1, (neighbor // 3) % 3 - 1, neighbor // 9 - 1))
        for index in range(offsets[key], offsets[key + 1]):
            other = order[index]
            if triangles:
                c = primitives[other, 0]
                d = primitives[other, 1]
                e = primitives[other, 2]
            else:
                c = primitives[other, 2]
                d = primitives[other, 3]
                e = d
            if a == c or a == d or a == e or b == c or b == d:
                continue
            if world[a] != world[c] and world[a] >= 0 and world[c] >= 0:
                continue
            other_low = wp.min(x[c], wp.min(x[d], x[e]))
            other_high = wp.max(x[c], wp.max(x[d], x[e]))
            gap = wp.max(wp.vec3(0.0), wp.max(low - other_high, other_low - high))
            if wp.length_sq(gap) >= (radius + 1.0e-6) * (radius + 1.0e-6):
                continue
            if filters:
                first = filter_offsets[source]
                end = binary_search(filters, other, first, filter_offsets[source + 1])
                if end > first and filters[end - 1] == other:
                    continue
            distance = _distance(x, a, b, c, d, e, triangles, epsilon)
            if distance < radius:
                if exclusion > 0.0 and _distance(rest, a, b, c, d, e, triangles, epsilon) < exclusion:
                    continue
                nearest = wp.min(nearest, distance)
                if count < capacity:
                    pairs[2 * (start + count)] = source
                    pairs[2 * (start + count) + 1] = other
                count += 1
    # Newton clamps these raw counts to capacity when reading the rows.
    counts[source] = count
    min_dist[source] = nearest


class GridDetector:
    """Reuse the same workspace for the triangle grid and the edge grid at each detection."""

    def __init__(self, model: newton.Model, info: TriMeshCollisionInfo, filters: tuple, epsilon: float):
        self.model = model
        self.info = info
        self.vertex_filters, self.edge_filters = filters
        self.epsilon = epsilon
        n = max(model.tri_count, model.edge_count)
        self.centers = wp.empty(n, dtype=wp.vec3, device=model.device)
        self.extent = wp.empty(1, dtype=float, device=model.device)
        # Stable radix sort needs twice the number of keys and values.
        self.keys = wp.empty(2 * n, dtype=int, device=model.device)
        self.order = wp.empty_like(self.keys)
        self.histogram = wp.empty(64**3 + 1, dtype=int, device=model.device)
        self.offsets = wp.empty_like(self.histogram)

    def detect(self, x: wp.array, radius: float, exclusion: float) -> None:
        """Fill the same pair buffers that the Newton detector supplies to SolverVBD."""
        model, info = self.model, self.info
        info.triangle_colliding_vertices_min_dist.fill_(radius)
        for triangles, primitives, filters, rows, pairs, counts, nearest in (
            (
                True,
                model.tri_indices,
                self.vertex_filters,
                info.vertex_colliding_triangles_offsets,
                info.vertex_colliding_triangles,
                info.vertex_colliding_triangles_count,
                info.vertex_colliding_triangles_min_dist,
            ),
            (
                False,
                model.edge_indices,
                self.edge_filters,
                info.edge_colliding_edges_offsets,
                info.edge_colliding_edges,
                info.edge_colliding_edges_count,
                info.edge_colliding_edges_min_dist,
            ),
        ):
            n = model.tri_count if triangles else model.edge_count
            if not n:
                continue
            self.extent.zero_()
            self.histogram.zero_()
            wp.launch(
                _grid_centers_extent,
                dim=n,
                inputs=[x, primitives, triangles],
                outputs=[self.centers, self.extent],
                device=model.device,
            )
            wp.launch(
                _grid_keys_histogram,
                dim=n,
                inputs=[self.centers, self.extent, radius, triangles],
                outputs=[self.keys, self.order, self.histogram],
                device=model.device,
            )
            wp.utils.array_scan(self.histogram, self.offsets, inclusive=False)
            wp.utils.radix_sort_pairs(self.keys, self.order, n)
            pairs.fill_(-1)
            wp.launch(
                _query_contacts,
                dim=counts.shape[0],
                inputs=[
                    x,
                    model.particle_q,
                    model.particle_world,
                    primitives,
                    triangles,
                    radius,
                    exclusion,
                    self.epsilon,
                    self.centers,
                    self.extent,
                    self.order,
                    self.offsets,
                    *filters,
                    rows,
                ],
                outputs=[pairs, counts, nearest],
                device=model.device,
            )
