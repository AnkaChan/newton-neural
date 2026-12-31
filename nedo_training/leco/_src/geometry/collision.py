from dataclasses import replace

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
    def detect(self, positions, radius, *, rest_exclusion_radius=0.0, edge_parallel_epsilon=None, complete=False):
        """Return all hits for inference or null capacities. Preserve finite training buffers."""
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
            kind="vt", capacity=None if complete else model.config.vertex_contact_buffer_size, **common)
        first, second = query_contact_pairs(
            positions, model.rest, model.edges, model.edge_edge_filter,
            kind="ee", capacity=None if complete else model.config.edge_contact_buffer_size, **common)
        if model.config.undirected_edge_contacts:
            keep = first < second
            first, second = first[keep].contiguous(), second[keep].contiguous()
        return CollisionInfo(vertex, face, first, second)


class SurfaceDetector(Detector):
    """Query only the vertices of the contact surface: the interior vertices of tets have no contact.

    The detector holds the model of the surface vertices. Face and edge rows keep their order, so only
    vertex IDs are mapped back to the full mesh.
    """

    def __init__(self, model, *, broad_phase="bvh"):
        ids = model.faces.unique()
        local = torch.full((len(model.rest),), -1, dtype=torch.long, device=ids.device)
        local[ids] = torch.arange(len(ids), device=ids.device)
        keys, faces = model.vertex_triangle_filter, len(model.faces)
        # Sorted IDs keep the keys ordered; interior vertices have no keys.
        super().__init__(replace(model, rest=model.rest[ids], faces=local[model.faces], edges=local[model.edges],
                                 vertex_triangle_filter=local[keys // faces] * faces + keys % faces),
                         broad_phase=broad_phase)
        self.surface_ids = ids

    def full(self, vertex):
        """Vertex IDs of the full mesh from surface IDs; a negative ID marks an empty row."""
        return torch.where(vertex < 0, vertex, self.surface_ids[vertex.clamp_min(0)])

    @torch.no_grad()
    def detect(self, positions, radius, **kwargs):
        contacts = super().detect(positions[self.surface_ids], radius, **kwargs)
        return replace(contacts, vertex_ids=self.full(contacts.vertex_ids))


@torch.no_grad()
def detect_batch(detectors, positions, radius, *, rest_exclusion_radius=0.0):
    model = detectors[0].model
    surface = isinstance(detectors[0], SurfaceDetector)
    if surface:
        positions = positions[:, detectors[0].surface_ids].contiguous()
    if model.config.undirected_edge_contacts:
        raise NotImplementedError("undirected_edge_contacts is an inference option; the batched path keeps directed pairs")
    common = dict(radius=radius, rest_radius=rest_exclusion_radius,
                  parallel_epsilon=model.config.edge_parallel_epsilon,
                  workspaces=[d.workspace for d in detectors])
    vt = query_contact_pairs_batch(positions, model.rest, model.faces, model.vertex_triangle_filter,
                                   kind="vt", capacity=model.config.vertex_contact_buffer_size, **common)
    ee = query_contact_pairs_batch(positions, model.rest, model.edges, model.edge_edge_filter,
                                   kind="ee", capacity=model.config.edge_contact_buffer_size, **common)
    if surface:
        vt = [(detectors[0].full(vertex), face) for vertex, face in vt]
    return [CollisionInfo(*v, *e) for v, e in zip(vt, ee)]
