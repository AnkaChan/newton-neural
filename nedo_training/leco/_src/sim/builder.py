import torch
import torch.nn.functional as F

from .model import Material, Model, PhysicsConfig, TetMaterial
from ..geometry.topology import contact_filter_keys, mesh_topology, object_ranges, tet_topology


class ModelBuilder:
    """Own geometry frozen by the first build; apply materials independently.

    `faces` are the cloth triangles and `tets` [T, 4] the tetrahedra; both index the one vertex array `rest`.
    A scene has cloth, tets, or both; a vertex belongs to cloth or to tets, not to both. `objects` [N] gives
    the deformable object of each vertex, in consecutive vertex ranges. None: the mesh is one object without
    tets; with tets the cloth is one object and each connected tet body is one.
    """

    def __init__(self, rest, faces, *, pinned=None, tets=None, objects=None):
        self.rest, self.faces = rest, faces
        self.pinned = pinned
        self.tets, self.objects = tets, objects
        self._geometry = None
        self._filters = {}

    def build(self, material=None, config=None, tet_material=None):
        """`tet_material`: one TetMaterial for all tets, or one per object that has tets, in vertex order."""
        material, config = material or Material(), config or PhysicsConfig()
        if self._geometry is None:
            self._geometry = self._build_geometry()
        geometry = self._geometry
        rings = config.topological_filter_rings
        if rings not in self._filters:
            self._filters[rings] = contact_filter_keys(
                geometry["faces"], geometry["edges"], len(geometry["rest"]), rings)
        vt_filter, ee_filter = self._filters[rings]
        mass, tets = self._vertex_area * material.density, {}
        if self.tets is not None:
            tets = self._tet_fields(mass, tet_material)
        return Model(**geometry, **self._objects, **tets,
                     vertex_mass=mass,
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
        if faces.ndim != 2 or faces.shape[1] != 3 or not (faces.numel() or self.tets is not None):
            raise ValueError("faces must contain triangles [F, 3]")
        if faces.numel() and (faces.min() < 0 or faces.max() >= len(rest)):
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
        if self.tets is None and (vertex_area == 0).any():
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
        dm_inverse = torch.linalg.inv(dm)
        objects, elements = self.objects, [faces]
        if self.tets is not None:
            # The contact surface gets the boundary triangles of the tets: zero area, so no membrane energy.
            tets, boundary, boundary_edges, element_edges, tet_objects = tet_topology(self.tets, faces, edges, len(rest))
            objects, elements = tet_objects if objects is None else objects, [faces, tets]
            corners = rest[tets]
            # Columns are the edge vectors from the first corner, as Newton's tet_poses before the inverse.
            tet_dm = (corners[:, 1:] - corners[:, :1]).transpose(1, 2).double()
            volume = torch.linalg.det(tet_dm).to(rest.dtype) / 6
            if (volume <= 0).any():
                raise ValueError("rest tetrahedra must have positive volume")
            if ((vertex_area == 0) != torch.zeros_like(pinned).index_fill_(0, tets.flatten(), True)).any():
                raise ValueError("every vertex must belong to a cloth triangle or to a tetrahedron, not to both")
            faces, edges = torch.cat((faces, boundary)), torch.cat((edges, boundary_edges))
            dm_inverse = torch.cat((dm_inverse, torch.eye(2, dtype=rest.dtype, device=rest.device).expand(len(boundary), 2, 2)))
            area = torch.cat((area, area.new_zeros(len(boundary))))
            self._tets = dict(
                tets=tets, tet_dm_inverse=torch.linalg.inv(tet_dm).to(rest.dtype).contiguous(), element_edges=element_edges,
                element_edge_length=(rest[element_edges[:, 1]] - rest[element_edges[:, 0]]).norm(dim=-1))
            self._tet_volume = volume
        self._objects = {}
        if objects is not None:
            objects = object_ranges(objects, len(rest), elements).to(rest.device)
            sizes = tuple(torch.bincount(objects).tolist())
            self._objects = dict(object_sizes=sizes) if len(sizes) > 1 else {}
            self._tet_object = objects[tets[:, 0]] if self.tets is not None else None
        return dict(rest=rest, faces=faces, edges=edges, bending_indices=bending_indices,
                    dm_inverse=dm_inverse, face_area=area,
                    rest_edge_length=(rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1), pinned=pinned)

    def _tet_fields(self, mass, tet_material):
        """Tet fields of the model; adds the masses of the tets (volume densities) to the cloth masses."""
        materials = tet_material or TetMaterial()
        bodies = self._tet_object.unique()
        if isinstance(materials, TetMaterial):
            materials = [materials] * len(bodies)
        if len(materials) != len(bodies):
            raise ValueError("tet_material must be one material, or one for each object that has tets")
        # Per tet: density, k_mu, k_lambda, k_damp.
        table = mass.new_tensor([[m.density, *m.lame, m.damping] for m in materials])
        table = table[torch.searchsorted(bodies, self._tet_object)]
        for corner in range(4):
            mass.index_add_(0, self._tets["tets"][:, corner], table[:, 0] * self._tet_volume / 4)
        return dict(self._tets, tet_materials=table[:, 1:].contiguous())
