"""Input and output layers that make the learned optimizer equivariant to rigid motions (network.equivariance).

A rigid motion of the scene rotates (or mirrors) the gradient and the history vectors of every vertex.
Translations change no network input. The update must rotate in the same way.

frame   The vectors are written in a canonical frame of the mesh, built from moments of the vertex
        positions. The trunk and the direction head are those of the baseline. The direction is rotated
        back into the world frame.
basis   The trunk reads only inner products of the vectors of a vertex and of its neighbour means. The
        direction is a sum of the same vectors with coefficients from the direction head.
"""
import torch

from .features import soft_clip


def norm_clip(vectors: torch.Tensor) -> torch.Tensor:
    """The soft clip of features.soft_clip, applied to the length of each vector and not to its coordinates."""
    length = vectors.norm(dim=-1, keepdim=True)
    return vectors * torch.where(length > 1e-6, soft_clip(length) / length.clamp_min(1e-6), 1.0)


def bounded(vectors: torch.Tensor) -> torch.Tensor:
    """Length below one, direction unchanged; the equivariant form of the per-coordinate tanh of the baseline."""
    # The floor keeps the derivative finite at zero, where training starts.
    length = (vectors.square().sum(-1, keepdim=True) + 1e-12).sqrt()
    return vectors * (torch.tanh(length) / length)


def basis_invariants(basis: torch.Tensor, first: torch.Tensor, second: torch.Tensor,
                     up: torch.Tensor | None = None) -> torch.Tensor:
    """All inner products of the basis vectors [vertices, K, 3], scaled to grow linearly with the vectors.

    The K lengths and the K (K - 1) / 2 products of the pairs (first, second) fix the K vectors up to one
    rotation or reflection, so the trunk loses nothing but the orientation. With `up` (unit vector [3]) the
    components along it are added; the invariance is then only about that axis.
    """
    gram = basis @ basis.transpose(-1, -2)
    length = gram.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt()
    cross = gram[:, first, second] / (length[:, first] * length[:, second]).sqrt().clamp_min(1e-6)
    parts = [length, cross]
    if up is not None:
        parts.append(basis @ up)
    return torch.cat(parts, -1)


def _frame(count: torch.Tensor, second: torch.Tensor, third: torch.Tensor) -> torch.Tensor:
    """Axes [meshes, 3, 3] (columns) from the centred second moment S = sum p p^T and the third moment w = sum |p|^2 p.

    Axis 1 is the direction of w. Axis 2 is S w made orthogonal to axis 1. Axis 3 is their cross product,
    with the sign of S S w along it. Each axis is a true vector, so the frame follows rotations and
    reflections of the mesh. No eigenvectors are needed, so there is no free sign and no order to choose.
    The frame is not defined for a mesh with a symmetry (w = 0, or w an eigenvector of S). The tiny world
    axes below then keep it finite and orthonormal; it is not equivariant in that case.
    """
    radius = (second.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) / count).clamp_min(1e-30).sqrt()
    shape = second / (count * radius ** 2)[:, :, None]                # trace one
    skew = third / (count * radius ** 3)                             # no unit
    x, y, z = torch.eye(3, dtype=second.dtype, device=second.device).unbind()
    unit = lambda value: torch.nn.functional.normalize(value, dim=-1, eps=1e-200)
    first_axis = unit(skew + 1e-30 * x)
    moved = (shape @ first_axis[:, :, None]).squeeze(-1)
    rest = moved + 1e-30 * y + 1e-33 * z
    for _ in range(2):                                               # the second pass removes the rounding of the first
        rest = rest - (rest * first_axis).sum(-1, keepdim=True) * first_axis
    second_axis = unit(rest)
    normal = torch.linalg.cross(first_axis, second_axis)
    side = ((shape @ moved[:, :, None]).squeeze(-1) * normal).sum(-1, keepdim=True)
    third_axis = torch.where(side < 0, -normal, normal)
    return torch.stack((first_axis, second_axis, third_axis), -1)


def moment_frame(positions: torch.Tensor) -> torch.Tensor:
    """Canonical axes [batch, 3, 3] of meshes with the same vertex count; positions [batch, vertices, 3].

    Moments are summed in FP64: the frame must agree to rounding between a scene and its rotated copy.
    """
    points = positions.detach().double()
    points = points - points.mean(1, keepdim=True)
    count = points.new_full((len(points), 1), points.shape[1])
    second = points.transpose(1, 2) @ points
    third = (points * points.square().sum(-1, keepdim=True)).sum(1)
    return _frame(count, second, third).to(positions.dtype)


def packed_moment_frame(positions: torch.Tensor, lengths: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
    """The same axes [meshes, 3, 3] for disjoint meshes of different sizes; positions [vertices, 3]."""
    def total(value):
        return torch.segment_reduce(value, "sum", lengths=lengths, unsafe=True)

    points = positions.detach().double()
    count = lengths.to(points.dtype)[:, None]
    points = points - (total(points) / count)[node_ids]
    second = total((points[:, :, None] * points[:, None, :]).flatten(1)).unflatten(1, (3, 3))
    third = total(points * points.square().sum(-1, keepdim=True))
    return _frame(count, second, third).to(positions.dtype)
