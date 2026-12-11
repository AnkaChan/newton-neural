from functools import lru_cache

import torch
import warp as wp

from .warp_distance import triangle_closest_point

wp.set_module_options({"enable_backward": False})

# Temporary storage for unbounded queries. Rows that overflow are queried again.
_QUERY_CACHE_CAPACITY = {"vt": 256, "ee": 512}


@lru_cache(maxsize=32)
def _stream_from_torch(stream):
    # Keep one Warp registration alive for each Torch stream used by capture.
    return wp.stream_from_torch(stream)


def _warp_stream(device):
    return _stream_from_torch(torch.cuda.current_stream(device)) if device.type == "cuda" else None


def _from_torch(tensor, *, dtype=None):
    return wp.from_torch(tensor, dtype=dtype, requires_grad=False)


@wp.kernel
def _primitive_bounds(position: wp.array[wp.vec3], primitives: wp.array2d[wp.int64],
                      lower: wp.array[wp.vec3], upper: wp.array[wp.vec3]):
    row = wp.tid()
    lo = position[primitives[row, 0]]
    hi = lo
    for corner in range(1, primitives.shape[1]):
        point = position[primitives[row, corner]]
        lo = wp.min(lo, point)
        hi = wp.max(hi, point)
    lower[row] = lo
    upper[row] = hi


@wp.kernel
def _primitive_spheres(position: wp.array[wp.vec3], primitives: wp.array2d[wp.int64],
                       centers: wp.array[wp.vec3], radii: wp.array[float]):
    i = wp.tid()
    lo = position[primitives[i, 0]]
    hi = lo
    for corner in range(1, primitives.shape[1]):
        lo = wp.min(lo, position[primitives[i, corner]])
        hi = wp.max(hi, position[primitives[i, corner]])
    center = (lo + hi) * .5
    radius = float(0.0)
    for corner in range(primitives.shape[1]):
        radius = wp.max(radius, wp.length(position[primitives[i, corner]] - center))
    centers[i] = center
    radii[i] = radius

@wp.kernel
def _mark_excluded(keys: wp.array[wp.int64], bits: wp.array[wp.int64]):
    key = keys[wp.tid()]
    wp.atomic_or(bits, int(key >> wp.int64(6)), wp.int64(1) << (key & wp.int64(63)))


class CollisionWorkspace:
    def __init__(self, broad_phase="bvh"):
        self.broad_phase = broad_phase
        self.bounds = {}
        self.entries = {}
        self.buffers = {}
        self.filters = {}

    def filter_offsets(self, kind, filters, count, primitive_count):
        cached = self.filters.get(kind)
        if cached is None or cached[0] is not filters or cached[1:4] != (filters._version, count, primitive_count):
            offsets = torch.searchsorted(filters, torch.arange(count + 1, device=filters.device) * primitive_count)
            cached = filters, filters._version, count, primitive_count, offsets
            if self.broad_phase == "hash_grid":
                # One bit per pair replaces binary searches of excluded neighbors.
                bits = torch.zeros((count * primitive_count + 63) // 64, dtype=torch.int64, device=filters.device)
                with wp.ScopedStream(_warp_stream(filters.device)):
                    wp.launch(_mark_excluded, filters.numel(), inputs=[_from_torch(filters), _from_torch(bits)],
                              device=wp.device_from_torch(filters.device))
                cached += (bits,)
            self.filters[kind] = cached
        return cached[4]

    def contact_buffers(self, key, count, capacity, device):
        """Counts include overflow; target rows have fixed capacity."""
        if (key not in self.buffers or self.buffers[key][0].shape != (count, capacity)
                or self.buffers[key][0].device != device):
            self.buffers[key] = (torch.empty((count, capacity), dtype=torch.long, device=device),
                                 torch.empty(count, dtype=torch.long, device=device))
        return self.buffers[key]

    def filter_keys(self, kind, filters):
        return self.filters[kind][5] if self.broad_phase == "hash_grid" else filters

    def refit(self, key, position, rest, primitives, radius):
        if self.broad_phase == "hash_grid":
            if key not in self.entries:
                grid = wp.HashGrid(64, 64, 64, device=wp.device_from_torch(position.device))
                self.entries[key] = grid, position.new_empty((len(primitives), 3)), position.new_empty(len(primitives))
            grid, centers, radii = self.entries[key]
            wp.launch(_primitive_spheres, len(primitives), inputs=[_from_torch(position, dtype=wp.vec3),
                      _from_torch(primitives), _from_torch(centers, dtype=wp.vec3), _from_torch(radii)])
            bound = float(radii.max()) + 1.e-6
            self.bounds[key] = bound
            grid.build(_from_torch(centers, dtype=wp.vec3), radius + bound)
            return grid
        if key not in self.entries:
            lower = position.new_empty((len(primitives), 3))
            upper = torch.empty_like(lower)
            wp.launch(_primitive_bounds, len(primitives), inputs=[_from_torch(rest, dtype=wp.vec3),
                      _from_torch(primitives), _from_torch(lower, dtype=wp.vec3), _from_torch(upper, dtype=wp.vec3)],
                      device=wp.device_from_torch(position.device))
            # Rest geometry fixes the traversal order across checkpoint restores.
            bvh = wp.Bvh(_from_torch(lower, dtype=wp.vec3), _from_torch(upper, dtype=wp.vec3))
            self.entries[key] = bvh, lower, upper
        bvh, lower, upper = self.entries[key]
        wp.launch(_primitive_bounds, len(primitives), inputs=[_from_torch(position, dtype=wp.vec3),
                  _from_torch(primitives), _from_torch(lower, dtype=wp.vec3), _from_torch(upper, dtype=wp.vec3)],
                  device=wp.device_from_torch(position.device))
        bvh.refit()
        return bvh


@wp.func
def _excluded(key: wp.int64, keys: wp.array[wp.int64], begin: int, end: int):
    lo = begin
    hi = end
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    if lo < end:
        return keys[lo] == key
    return False


@wp.kernel
def _pack_cached_rows(counts: wp.array[wp.int64], cached: wp.array2d[wp.int64],
                      offsets: wp.array[wp.int64], sources: wp.array[wp.int64],
                      targets: wp.array[wp.int64], queries_per_mesh: int):
    row, lane = wp.tid()
    count = int(counts[row])
    if count <= cached.shape[1]:
        for slot in range(lane, count, 32):
            index = offsets[row] + wp.int64(slot)
            targets[index] = cached[row, slot]
            sources[index] = wp.int64(row % queries_per_mesh)


def _make_vertex_triangle(use_hash_grid):
    @wp.func
    def _vertex_triangle_row(
        vertex: int,
        position: wp.array[wp.vec3], rest: wp.array[wp.vec3],
        faces: wp.array2d[wp.int64], filters: wp.array[wp.int64], filter_offsets: wp.array[wp.int64],
        bvh: wp.uint64, bound: float, radius: float, rest_radius: float,
        counts: wp.array[wp.int64], targets: wp.array[wp.int64],
        offsets: wp.array[wp.int64], capacity: int, cached: wp.array[wp.int64], sources: wp.array[wp.int64], row: int,
    ):
        if capacity < 0 and counts[row] <= wp.int64(cached.shape[0] // counts.shape[0]):
            return
        point = position[vertex]
        if wp.static(use_hash_grid):
            query = wp.hash_grid_query(bvh, point, radius + bound)
        else:
            query = wp.bvh_query_aabb(bvh, point - wp.vec3(radius), point + wp.vec3(radius))
        face = int(0)
        count = int(0)
        while True:
            if wp.static(use_hash_grid):
                found = wp.hash_grid_query_next(query, face)
            else:
                found = wp.bvh_query_next(query, face)
            if not found:
                break
            a, b, c = faces[face, 0], faces[face, 1], faces[face, 2]
            if vertex == a or vertex == b or vertex == c:
                continue
            if wp.static(use_hash_grid):
                lo = wp.min(position[a], wp.min(position[b], position[c]))
                hi = wp.max(position[a], wp.max(position[b], position[c]))
                delta = wp.max(wp.max(lo - point, point - hi), wp.vec3(0.0))
                if wp.length_sq(delta) > (radius + 1.e-6) * (radius + 1.e-6):
                    continue
            closest, _bary = triangle_closest_point(position[a], position[b], position[c], point)
            if rest_radius > 0.0:
                rest_closest, _rest_bary = triangle_closest_point(rest[a], rest[b], rest[c], rest[vertex])
                if wp.length(rest_closest - rest[vertex]) < rest_radius:
                    continue
            if wp.length(closest - point) < radius:
                key = wp.int64(vertex) * wp.int64(faces.shape[0]) + wp.int64(face)
                if wp.static(use_hash_grid):
                    excluded = (filters[int(key >> wp.int64(6))] & (wp.int64(1) << (key & wp.int64(63)))) != wp.int64(0)
                else:
                    excluded = _excluded(key, filters, int(filter_offsets[vertex]), int(filter_offsets[vertex + 1]))
                if excluded:
                    continue
                if capacity < 0:
                    targets[offsets[row] + wp.int64(count)] = wp.int64(face)
                    sources[offsets[row] + wp.int64(count)] = wp.int64(vertex)
                elif count < capacity:
                    targets[wp.int64(row) * wp.int64(capacity) + wp.int64(count)] = wp.int64(face)
                count += 1
        counts[row] = wp.int64(count)

    @wp.kernel
    def _vertex_triangle(
        position: wp.array[wp.vec3], rest: wp.array[wp.vec3],
        faces: wp.array2d[wp.int64], filters: wp.array[wp.int64], filter_offsets: wp.array[wp.int64],
        bvh: wp.uint64, bound: float, radius: float, rest_radius: float,
        counts: wp.array[wp.int64], targets: wp.array[wp.int64],
        offsets: wp.array[wp.int64], capacity: int, cached: wp.array[wp.int64], sources: wp.array[wp.int64],
    ):
        _vertex_triangle_row(wp.tid(), position, rest, faces, filters, filter_offsets, bvh, bound, radius, rest_radius, counts, targets, offsets, capacity, cached, sources, wp.tid())


    @wp.kernel
    def _vertex_triangle_batch(
        position: wp.array2d[wp.vec3], rest: wp.array[wp.vec3],
        faces: wp.array2d[wp.int64], filters: wp.array[wp.int64], filter_offsets: wp.array[wp.int64],
        bvh: wp.array[wp.uint64], bounds: wp.array[float], radius: float, rest_radius: float,
        counts: wp.array[wp.int64], targets: wp.array[wp.int64],
        offsets: wp.array[wp.int64], capacity: int, cached: wp.array[wp.int64], sources: wp.array[wp.int64],
    ):
        row, index = wp.tid()
        _vertex_triangle_row(index, position[row], rest, faces, filters, filter_offsets, bvh[row], bounds[row], radius, rest_radius, counts, targets, offsets, capacity, cached, sources, row * position.shape[1] + index)
    return _vertex_triangle, _vertex_triangle_batch


_vertex_triangle, _vertex_triangle_batch = _make_vertex_triangle(False)
_vertex_triangle_hash, _vertex_triangle_hash_batch = _make_vertex_triangle(True)


def _make_edge_edge(use_hash_grid):
    @wp.func
    def _edge_edge_row(
        edge: int,
        position: wp.array[wp.vec3], rest: wp.array[wp.vec3],
        edges: wp.array2d[wp.int64], filters: wp.array[wp.int64], filter_offsets: wp.array[wp.int64],
        bvh: wp.uint64, bound: float, radius: float, rest_radius: float, parallel_epsilon: float,
        counts: wp.array[wp.int64], targets: wp.array[wp.int64],
        offsets: wp.array[wp.int64], capacity: int, cached: wp.array[wp.int64], sources: wp.array[wp.int64], row: int,
    ):
        if capacity < 0 and counts[row] <= wp.int64(cached.shape[0] // counts.shape[0]):
            return
        a, b = edges[edge, 0], edges[edge, 1]
        p0, p1 = position[a], position[b]
        if wp.static(use_hash_grid):
            query = wp.hash_grid_query(bvh, (p0 + p1) * .5, radius + bound + wp.length(p1 - p0) * .5 + 1.e-6)
        else:
            query = wp.bvh_query_aabb(bvh, wp.min(p0, p1) - wp.vec3(radius), wp.max(p0, p1) + wp.vec3(radius))
        other = int(0)
        count = int(0)
        while True:
            if wp.static(use_hash_grid):
                found = wp.hash_grid_query_next(query, other)
            else:
                found = wp.bvh_query_next(query, other)
            if not found:
                break
            c, d = edges[other, 0], edges[other, 1]
            if a == c or a == d or b == c or b == d:
                continue
            if wp.static(use_hash_grid):
                delta = wp.max(wp.max(wp.min(p0, p1) - wp.max(position[c], position[d]),
                                     wp.min(position[c], position[d]) - wp.max(p0, p1)), wp.vec3(0.0))
                if wp.length_sq(delta) > (radius + 1.e-6) * (radius + 1.e-6):
                    continue
            closest = wp.closest_point_edge_edge(p0, p1, position[c], position[d], parallel_epsilon)
            if rest_radius > 0.0:
                rest_closest = wp.closest_point_edge_edge(rest[a], rest[b], rest[c], rest[d], parallel_epsilon)
                if rest_closest[2] < rest_radius:
                    continue
            if closest[2] < radius:
                key = wp.int64(edge) * wp.int64(edges.shape[0]) + wp.int64(other)
                if wp.static(use_hash_grid):
                    excluded = (filters[int(key >> wp.int64(6))] & (wp.int64(1) << (key & wp.int64(63)))) != wp.int64(0)
                else:
                    excluded = _excluded(key, filters, int(filter_offsets[edge]), int(filter_offsets[edge + 1]))
                if excluded:
                    continue
                if capacity < 0:
                    targets[offsets[row] + wp.int64(count)] = wp.int64(other)
                    sources[offsets[row] + wp.int64(count)] = wp.int64(edge)
                elif count < capacity:
                    targets[wp.int64(row) * wp.int64(capacity) + wp.int64(count)] = wp.int64(other)
                count += 1
        counts[row] = wp.int64(count)

    @wp.kernel
    def _edge_edge(
        position: wp.array[wp.vec3], rest: wp.array[wp.vec3],
        edges: wp.array2d[wp.int64], filters: wp.array[wp.int64], filter_offsets: wp.array[wp.int64],
        bvh: wp.uint64, bound: float, radius: float, rest_radius: float, parallel_epsilon: float,
        counts: wp.array[wp.int64], targets: wp.array[wp.int64],
        offsets: wp.array[wp.int64], capacity: int, cached: wp.array[wp.int64], sources: wp.array[wp.int64],
    ):
        _edge_edge_row(wp.tid(), position, rest, edges, filters, filter_offsets, bvh, bound, radius, rest_radius, parallel_epsilon, counts, targets, offsets, capacity, cached, sources, wp.tid())


    @wp.kernel
    def _edge_edge_batch(
        position: wp.array2d[wp.vec3], rest: wp.array[wp.vec3],
        edges: wp.array2d[wp.int64], filters: wp.array[wp.int64], filter_offsets: wp.array[wp.int64],
        bvh: wp.array[wp.uint64], bounds: wp.array[float], radius: float, rest_radius: float, parallel_epsilon: float,
        counts: wp.array[wp.int64], targets: wp.array[wp.int64],
        offsets: wp.array[wp.int64], capacity: int, cached: wp.array[wp.int64], sources: wp.array[wp.int64],
    ):
        row, index = wp.tid()
        _edge_edge_row(index, position[row], rest, edges, filters, filter_offsets, bvh[row], bounds[row], radius, rest_radius, parallel_epsilon, counts, targets, offsets, capacity, cached, sources, row * edges.shape[0] + index)
    return _edge_edge, _edge_edge_batch


_edge_edge, _edge_edge_batch = _make_edge_edge(False)
_edge_edge_hash, _edge_edge_hash_batch = _make_edge_edge(True)


def _query(kernel, dim, inputs, counts, targets, capacity, device):
    offsets = counts.new_empty(0)
    sources = offsets
    with wp.ScopedStream(_warp_stream(device)):
        wp.launch(kernel, dim, inputs=inputs + [_from_torch(counts.flatten()),
                  _from_torch(targets.flatten()), _from_torch(offsets), targets.shape[-1], _from_torch(offsets), _from_torch(sources)],
                  device=wp.device_from_torch(device))
        if capacity is None:
            offsets = torch.cat((counts.new_zeros(1), counts.flatten().cumsum(0)))
            cached = targets
            size = int(offsets[-1])
            # Round allocations so the CUDA allocator can reuse them as counts vary.
            # Each result owns its storage; later detections cannot overwrite it.
            storage = counts.new_empty((2, 1 << max(size - 1, 0).bit_length()))
            sources, targets = storage[:, :size].unbind()
            wp.launch(kernel, dim, inputs=inputs + [_from_torch(counts.flatten()),
                      _from_torch(targets), _from_torch(offsets), -1, _from_torch(cached.flatten()), _from_torch(sources)],
                      device=wp.device_from_torch(device))
            # One warp per row copies contiguous pairs; overflow rows were queried above.
            wp.launch(_pack_cached_rows, (counts.numel(), 32), inputs=[
                _from_torch(counts.flatten()), _from_torch(cached.reshape(-1, cached.shape[-1])),
                _from_torch(offsets), _from_torch(sources), _from_torch(targets), counts.shape[-1]],
                device=wp.device_from_torch(device))
    return sources, targets


@torch.no_grad()
def query_contact_pairs(position, rest, primitives, filters, *, radius, rest_radius, parallel_epsilon,
                        workspace, kind, capacity):
    """Keep all hits for null capacity, otherwise each row's first hits in traversal order."""
    wp.init()
    empty = primitives.new_empty(0)
    count_queries = len(position) if kind == "vt" else len(primitives)
    if not count_queries or not len(primitives):
        return empty, empty
    position = position.float().contiguous()
    rest = rest.float().contiguous()
    device = position.device
    filter_offsets = workspace.filter_offsets(kind, filters, count_queries, len(primitives))
    with wp.ScopedStream(_warp_stream(device)):
        bvh = workspace.refit(kind, position, rest, primitives, radius)
    filters = workspace.filter_keys(kind, filters)
    buffer_capacity = capacity if capacity is not None else _QUERY_CACHE_CAPACITY[kind]
    targets, counts = workspace.contact_buffers(kind, count_queries, buffer_capacity, device)
    common = [_from_torch(position, dtype=wp.vec3), _from_torch(rest, dtype=wp.vec3),
              _from_torch(primitives), _from_torch(filters), _from_torch(filter_offsets), wp.uint64(bvh.id),
              float(workspace.bounds.get(kind, 0.)), float(radius), float(rest_radius)]
    kernel = _vertex_triangle_hash if workspace.broad_phase == "hash_grid" else _vertex_triangle
    if kind == "ee":
        kernel = _edge_edge_hash if workspace.broad_phase == "hash_grid" else _edge_edge
        common.append(float(parallel_epsilon))

    first, targets = _query(kernel, count_queries, common, counts, targets, capacity, device)
    if capacity is None:
        return first, targets
    slots = torch.arange(capacity, device=device)
    first, slot = torch.nonzero(slots[None] < counts[:, None], as_tuple=True)
    return first, targets[first, slot]


@torch.no_grad()
def query_contact_pairs_batch(position, rest, primitives, filters, *, radius, rest_radius, parallel_epsilon,
                              workspaces, kind, capacity):
    """Share query launches while retaining each trajectory's traversal order."""
    wp.init()
    batch, vertices = position.shape[:2]
    count = vertices if kind == "vt" else len(primitives)
    if not count or not len(primitives):
        return [(primitives.new_empty(0), primitives.new_empty(0)) for _ in workspaces]
    filter_offsets = workspaces[0].filter_offsets(kind, filters, count, len(primitives))
    ids = []
    with wp.ScopedStream(_warp_stream(position.device), sync_enter=False, sync_exit=False):
        for row, workspace in enumerate(workspaces):
            ids.append(workspace.refit(kind, position[row], rest, primitives, radius).id)
        bvh_ids = torch.tensor(ids, dtype=torch.int64).to(position.device, non_blocking=True)
        bounds = torch.tensor([workspace.bounds.get(kind, 0.) for workspace in workspaces], dtype=torch.float32).to(position.device, non_blocking=True)
        filters = workspaces[0].filter_keys(kind, filters)
        counts = torch.empty((batch, count), dtype=torch.long, device=position.device)
        buffer_capacity = capacity if capacity is not None else _QUERY_CACHE_CAPACITY[kind]
        targets = torch.empty((batch, count, buffer_capacity), dtype=torch.long, device=position.device)
        inputs = [_from_torch(position, dtype=wp.vec3), _from_torch(rest, dtype=wp.vec3),
                  _from_torch(primitives), _from_torch(filters), _from_torch(filter_offsets),
                  _from_torch(bvh_ids, dtype=wp.uint64), _from_torch(bounds), float(radius), float(rest_radius)]
        kernel = _vertex_triangle_hash_batch if workspaces[0].broad_phase == "hash_grid" else _vertex_triangle_batch
        if kind == "ee":
            kernel = _edge_edge_hash_batch if workspaces[0].broad_phase == "hash_grid" else _edge_edge_batch
            inputs.append(float(parallel_epsilon))
        first, targets = _query(kernel, (batch, count), inputs, counts, targets, capacity, position.device)
    if capacity is None:
        sizes = counts.sum(1).cpu().tolist()
        return list(zip(first.split(sizes), targets.split(sizes)))
    slots = torch.arange(capacity, device=position.device)
    rows, first, slot = torch.nonzero(slots < counts[..., None], as_tuple=True)
    second = targets[rows, first, slot]
    sizes = torch.bincount(rows, minlength=batch).cpu().tolist()
    return list(zip(first.split(sizes), second.split(sizes)))
