import torch
import torch.nn.functional as F

from .model import Material, Model, PhysicsConfig
from ..geometry.topology import contact_filter_keys, mesh_topology


class ModelBuilder:
    """Own geometry frozen by the first build; apply materials independently."""

    def __init__(self, rest, faces, *, pinned=None):
        self.rest, self.faces = rest, faces
        self.pinned = pinned
        self._geometry = None
        self._filters = {}

    def build(self, material=None, config=None):
        material, config = material or Material(), config or PhysicsConfig()
        if self._geometry is None:
            self._geometry = self._build_geometry()
        geometry = self._geometry
        rings = config.topological_filter_rings
        if rings not in self._filters:
            self._filters[rings] = contact_filter_keys(
                geometry["faces"], geometry["edges"], len(geometry["rest"]), rings)
        vt_filter, ee_filter = self._filters[rings]
        return Model(**geometry,
                     vertex_mass=self._vertex_area * material.density,
                     bending_weight=material.edge_ke * self._hinge_length,
                     vertex_triangle_filter=vt_filter, edge_edge_filter=ee_filter,
                     material=material, config=config)

    def _build_geometry(self):
        rest = self.rest.detach().clone()
        if (rest.ndim != 2 or rest.shape[1] != 3 or rest.dtype not in (torch.float32, torch.float64)
                or not torch.isfinite(rest).all()):
            raise ValueError("rest must contain finite float32 or float64 positions [N, 3]")
        if self.faces.dtype not in (torch.int32, torch.int64):
            raise ValueError("faces must contain integer vertex indices")
        faces = self.faces.to(device=rest.device, dtype=torch.long).clone()
        if faces.ndim != 2 or faces.shape[1] != 3 or not faces.numel():
            raise ValueError("faces must contain triangles [F, 3]")
        if faces.min() < 0 or faces.max() >= len(rest):
            raise ValueError("face index outside the cloth mesh")
        if len(faces.sort(dim=1).values.unique(dim=0)) != len(faces):
            raise ValueError("cloth faces must not contain duplicate triangles")
        triangles = rest[faces]
        first, second = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        cross = torch.cross(first, second, dim=-1)
        area = 0.5 * cross.norm(dim=-1)
        if (area <= 1e-12).any():
            raise ValueError("rest triangles must have positive area")
        basis0 = F.normalize(first, dim=-1)
        basis1 = F.normalize(torch.cross(F.normalize(cross, dim=-1), basis0, dim=-1), dim=-1)
        dm = torch.stack((torch.stack(((first * basis0).sum(-1), (second * basis0).sum(-1)), -1),
                          torch.stack(((first * basis1).sum(-1), (second * basis1).sum(-1)), -1)), -2)
        vertex_area = rest.new_zeros(len(rest))
        for corner in range(3):
            vertex_area.index_add_(0, faces[:, corner], area / 3)
        if (vertex_area == 0).any():
            raise ValueError("every cloth vertex must belong to a triangle")
        edges, face_pairs, shared_edges = mesh_topology(faces)
        hinge_faces = faces[face_pairs]
        opposite = hinge_faces[(hinge_faces != shared_edges[:, None, :1])
                               & (hinge_faces != shared_edges[:, None, 1:])].reshape(-1, 2)
        bending_indices = torch.cat((opposite, shared_edges), dim=-1)
        hinge_length = (rest[shared_edges[:, 1]] - rest[shared_edges[:, 0]]).norm(dim=-1)
        if self.pinned is not None and self.pinned.dtype != torch.bool:
            raise ValueError("pinned must contain boolean values")
        pinned = (torch.zeros(len(rest), dtype=torch.bool, device=rest.device) if self.pinned is None
                  else self.pinned.to(device=rest.device, dtype=torch.bool).clone())
        if pinned.shape != (len(rest),):
            raise ValueError("pinned must have one entry per vertex")
        self._vertex_area = vertex_area
        self._hinge_length = hinge_length
        return dict(rest=rest, faces=faces, edges=edges, bending_indices=bending_indices,
                    dm_inverse=torch.linalg.inv(dm), face_area=area,
                    rest_edge_length=(rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1), pinned=pinned)
