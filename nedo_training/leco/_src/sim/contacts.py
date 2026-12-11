from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BodyContact:
    """Geometry frozen for one physical step.

    The nearest surface supplies query diagnostics.
    ``collision_*`` have shape (vertices, components, 3) and store the contact
    planes used by the physical energy. Motion follows the same surface point between frames.
    ``clearance`` is measured at detection time.
    """

    points: torch.Tensor
    displacement: torch.Tensor
    face_ids: torch.Tensor
    barycentric: torch.Tensor
    outward_normals: torch.Tensor
    clearance: torch.Tensor
    collision_points: torch.Tensor
    collision_displacement: torch.Tensor
    collision_normals: torch.Tensor

    @classmethod
    def single(cls, points, displacement, face_ids, barycentric, outward_normals, clearance):
        """Represent one collider without copying its contact planes."""
        return cls(points, displacement, face_ids, barycentric, outward_normals, clearance,
                   points[:, None], displacement[:, None], outward_normals[:, None])


@dataclass(frozen=True)
class CollisionInfo:
    """EE rows are directed; a reverse record is not implied."""

    vertex_ids: torch.Tensor
    face_ids: torch.Tensor
    first_edge_ids: torch.Tensor
    second_edge_ids: torch.Tensor
