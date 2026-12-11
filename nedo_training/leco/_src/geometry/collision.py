import torch

from .collision_kernels import CollisionWorkspace, query_contact_pairs, query_contact_pairs_batch
from ..sim.contacts import CollisionInfo


class Detector:
    def __init__(self, model, *, broad_phase="bvh"):
        self.model = model
        self.workspace = CollisionWorkspace(broad_phase)
        self.grid_query = None
        self.grid_key = None

    @torch.no_grad()
    def detect(self, positions, radius, *, rest_exclusion_radius=0.0, edge_parallel_epsilon=None):
        """Return nearby candidates, retaining all hits when capacities are null."""
        model = self.model
        if edge_parallel_epsilon is None:
            edge_parallel_epsilon = model.config.edge_parallel_epsilon
        if self.workspace.broad_phase == "hash_grid" and rest_exclusion_radius == 0.0:
            from .collision_grid import query_pairs

            return query_pairs(self, positions, radius, edge_parallel_epsilon)
        common = dict(radius=radius, rest_radius=rest_exclusion_radius,
                      parallel_epsilon=edge_parallel_epsilon, workspace=self.workspace)
        vertex, face = query_contact_pairs(
            positions, model.rest, model.faces, model.vertex_triangle_filter,
            kind="vt", capacity=model.config.vertex_contact_buffer_size, **common)
        first, second = query_contact_pairs(
            positions, model.rest, model.edges, model.edge_edge_filter,
            kind="ee", capacity=model.config.edge_contact_buffer_size, **common)
        if model.config.undirected_edge_contacts:
            keep = first < second
            first, second = first[keep].contiguous(), second[keep].contiguous()
        return CollisionInfo(vertex, face, first, second)


@torch.no_grad()
def detect_batch(detectors, positions, radius, *, rest_exclusion_radius=0.0):
    model = detectors[0].model
    if model.config.undirected_edge_contacts:
        raise NotImplementedError("undirected_edge_contacts is an inference option; the batched path keeps directed pairs")
    common = dict(radius=radius, rest_radius=rest_exclusion_radius,
                  parallel_epsilon=model.config.edge_parallel_epsilon,
                  workspaces=[d.workspace for d in detectors])
    vt = query_contact_pairs_batch(positions, model.rest, model.faces, model.vertex_triangle_filter,
                                   kind="vt", capacity=model.config.vertex_contact_buffer_size, **common)
    ee = query_contact_pairs_batch(positions, model.rest, model.edges, model.edge_edge_filter,
                                   kind="ee", capacity=model.config.edge_contact_buffer_size, **common)
    return [CollisionInfo(*v, *e) for v, e in zip(vt, ee)]
