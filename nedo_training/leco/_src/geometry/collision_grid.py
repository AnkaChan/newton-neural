"""Capture grid construction and tiled VT/EE queries in one CUDA graph."""
import torch
import triton
import warp as wp

from .collision_grid_kernels import histogram, pack, query
from .collision_kernels import _QUERY_CACHE_CAPACITY
from ..sim.contacts import CollisionInfo


@torch.compile(fullgraph=True, dynamic=False)
def grid_keys(positions, primitives, radius):
    points = positions[primitives]
    centers = (points.amin(1) + points.amax(1)) * .5
    bound = (points - centers[:, None]).square().sum(-1).sqrt().amax() + 1.e-6
    cell = radius + bound
    coords = torch.floor(centers / cell).int() & 63
    return coords[:, 0] + 64 * coords[:, 1] + 4096 * coords[:, 2], cell


class GridQuery:
    def __init__(self, detector, positions, radius, epsilon, capacities):
        wp.init()
        self.positions = positions.clone()
        self.model = detector.model
        self.radius, self.epsilon = radius, epsilon
        self.capacities = capacities
        self.limits = (self.model.config.vertex_contact_buffer_size, self.model.config.edge_contact_buffer_size)
        self.filters = []
        self.buffers = []
        self.primitives = (self.model.faces, self.model.edges)
        for kind, primitive, filters, rows, capacity in zip(
            ('vt', 'ee'), self.primitives,
            (self.model.vertex_triangle_filter, self.model.edge_edge_filter),
            (len(positions), len(self.model.edges)), capacities,
        ):
            detector.workspace.filter_offsets(kind, filters, rows, len(primitive))
            self.filters.append(detector.workspace.filter_keys(kind, filters))
            self.buffers.append((torch.empty((rows, capacity), device=positions.device, dtype=torch.int64),
                                 torch.empty(rows, device=positions.device, dtype=torch.int64)))
        stream = torch.cuda.Stream(device=positions.device)
        stream.wait_stream(torch.cuda.current_stream(positions.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.calculate()
        torch.cuda.current_stream(positions.device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.calculate()

    def calculate(self):
        summary = []
        self.kept, self.offsets = [], []
        for i, (primitives, filters, (targets, counts)) in enumerate(
            zip(self.primitives, self.filters, self.buffers)
        ):
            keys, cell = grid_keys(self.positions, primitives, self.radius)
            order = keys.argsort()
            cell_counts = torch.zeros(64**3, device=self.positions.device, dtype=torch.int32)
            histogram[(triton.cdiv(len(primitives), 256),)](keys, cell_counts, len(primitives), 256)
            cell_offsets = torch.cat((cell_counts.new_zeros(1), cell_counts.cumsum(0, dtype=torch.int32)))
            query[(counts.numel(),)](
                self.positions, primitives, order, cell_offsets, filters, targets, counts, cell,
                self.radius, self.epsilon, len(primitives), self.capacities[i], 128, i == 0,
                i == 1 and self.model.config.undirected_edge_contacts,
                num_warps=2, enable_fp_fusion=False,
            )
            kept = counts if self.limits[i] is None else counts.clamp_max(self.limits[i])
            offsets = torch.cat((counts.new_zeros(1), kept.cumsum(0)))
            self.kept.append(kept)
            self.offsets.append(offsets)
            summary.extend((offsets[-1], counts.max()))
        self.summary = torch.stack(summary)

    def __call__(self, positions):
        self.positions.copy_(positions)
        self.graph.replay()
        return self.summary.cpu().tolist()


def query_pairs(detector, positions, radius, epsilon):
    positions = positions.float().contiguous()
    model = detector.model
    limits = (model.config.vertex_contact_buffer_size, model.config.edge_contact_buffer_size)
    topology = (model.faces, model.edges, model.vertex_triangle_filter, model.edge_edge_filter)
    key = (radius, epsilon, limits, positions.device, model.config.undirected_edge_contacts,
           tuple((tensor.data_ptr(), tensor._version) for tensor in topology))
    if detector.grid_key != key:
        capacities = tuple(limit or _QUERY_CACHE_CAPACITY[kind] for kind, limit in zip(('vt', 'ee'), limits))
        detector.grid_query = GridQuery(detector, positions, radius, epsilon, capacities)
        detector.grid_key = key
    graph = detector.grid_query
    summary = graph(positions)
    if any(limit is None and summary[2*i+1] > graph.capacities[i] for i, limit in enumerate(limits)):
        capacities = tuple(limit or max(graph.capacities[i], 1 << (summary[2*i+1] - 1).bit_length())
                           for i, limit in enumerate(limits))
        graph = detector.grid_query = GridQuery(detector, positions, radius, epsilon, capacities)
        summary = graph(positions)
    outputs = []
    for i, kind in enumerate(('vt', 'ee')):
        cached, counts = graph.buffers[i]
        detector.workspace.buffers[kind] = cached, counts
        size = summary[2*i]
        storage = counts.new_empty((2, 1 << max(size - 1, 0).bit_length()))
        sources, targets = storage[:, :size].unbind()
        pack[(triton.cdiv(counts.numel(), 4),)](
            graph.kept[i], cached, graph.offsets[i], sources, targets,
            counts.numel(), cached.shape[1], 4, 32, num_warps=4,
        )
        outputs.extend((sources, targets))
    return CollisionInfo(*outputs)
