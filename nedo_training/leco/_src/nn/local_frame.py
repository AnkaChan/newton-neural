"""Per-vertex frames for network.equivariance: local.

A vertex and its 1-ring are a point set. The set has a 1:1 match between the rest shape X and the current
shape x. The best rigid transform of the rest set onto the current set (least squares, translation free)
has the rotation

    A_i = sum over k in S_i of (x_k - c)(X_k - C)^T        c, C: centroids of the two sets
    A_i = U S V^T,   R_i = U diag(1, 1, det(U V^T)) V^T

The frame of the vertex is its rest frame carried by this rotation: F_i = R_i Q_i. The rest frame
Q_i = [u_i v_i N_i] (columns) is fixed per mesh: N_i is the rest normal (its side comes from the winding of
the faces), u_i is a fixed reference direction projected into the tangent plane, and v_i = N_i x u_i.

A rotation G of the scene gives A_i -> G A_i, so R_i -> G R_i and F_i -> G F_i. Coordinates of world vectors
in F_i therefore do not change, for the whole scene and for any part that moves alone. The frames are not
differentiated: they are inputs of the network, like the gradient.
"""
from dataclasses import replace

import torch
import warp as wp

from ..geometry.collision_kernels import _from_torch, _warp_stream

# Share of the side axis in the reference direction: it keeps u defined where the rest surface is horizontal.
REFERENCE_TILT = 0.1


def rest_frames(rest: torch.Tensor, faces: torch.Tensor, up_axis: int) -> torch.Tensor:
    """Rest frames Q [vertices, 3, 3] with the columns u, v, N."""
    points = rest.double()
    a, b, c = points[faces].unbind(1)
    # The length of the cross product is twice the face area: an area-weighted vertex normal.
    face_normal = torch.linalg.cross(b - a, c - a)
    normal = torch.zeros_like(points).index_add_(0, faces.flatten(), face_normal.repeat_interleave(3, 0))
    axes = torch.eye(3, dtype=points.dtype, device=points.device)
    up, side, other = axes[up_axis], axes[(up_axis + 1) % 3], axes[(up_axis + 2) % 3]
    length = normal.norm(dim=-1, keepdim=True)
    normal = torch.where(length > 0, normal / length.clamp_min(1e-300), other)      # a vertex without a face
    reference = up + REFERENCE_TILT * side
    tangent = reference - (normal @ reference)[:, None] * normal
    # A normal along the reference direction leaves no tangent part: use the side axis there.
    fallback = side - (normal @ side)[:, None] * normal
    tangent = torch.where(tangent.norm(dim=-1, keepdim=True) > 1e-3, tangent, fallback)
    u = torch.nn.functional.normalize(tangent, dim=-1)
    return torch.stack((u, torch.linalg.cross(normal, u), normal), -1).to(rest.dtype)


def with_rest_frames(graph, rest: torch.Tensor, faces: torch.Tensor, up_axis: int):
    """The mesh graph with the rest data of the local frames: rest edge vectors and rest frames."""
    return replace(graph, rest_edge=(rest[graph.edges[0]] - rest[graph.edges[1]]).contiguous(),
                   rest_frame=rest_frames(rest, faces, up_axis).contiguous())


@wp.kernel(enable_backward=False)
def _fit_frames(positions: wp.array[wp.vec3], sources: wp.array[wp.int64], row_ptr: wp.array[wp.int64],
                rest_edge: wp.array[wp.vec3], rest_frame: wp.array[wp.mat33], frames: wp.array[wp.mat33]):
    i = wp.tid()
    begin = int(row_ptr[i])
    end = int(row_ptr[i + 1])
    origin = positions[i]
    mean = wp.vec3()
    rest_mean = wp.vec3()
    covariance = wp.mat33()
    # The row holds the 1-ring and the vertex itself (self loop), as vectors from the vertex.
    for e in range(begin, end):
        current = positions[int(sources[e])] - origin
        rest = rest_edge[e]
        mean += current
        rest_mean += rest
        covariance += wp.outer(current, rest)
    covariance -= wp.outer(mean, rest_mean) / float(wp.max(end - begin, 1))
    U = wp.mat33()
    S = wp.vec3()
    V = wp.mat33()
    wp.svd3(covariance, U, S, V)
    side = wp.sign(wp.determinant(U) * wp.determinant(V))
    frames[i] = U * wp.diag(wp.vec3(1.0, 1.0, side)) * wp.transpose(V) * rest_frame[i]


def local_frames(positions: torch.Tensor, graph) -> torch.Tensor:
    """Frames F [vertices, 3, 3] (columns: two tangents, normal) of the current positions [vertices, 3].

    One Warp kernel in FP32, as the positions. The frames agree with the exact fit (local_frames_reference
    in FP64) to 4e-7 in the median; a few vertices with a nearly collapsed 1-ring differ more.
    """
    if graph.rest_frame is None:
        raise ValueError("the graph has no rest frames: build it with with_rest_frames")
    if positions.device.type != "cuda" or positions.dtype != torch.float32:
        return local_frames_reference(positions, graph)
    wp.init()
    positions = positions.detach().contiguous()
    frames = torch.empty((len(positions), 3, 3), dtype=positions.dtype, device=positions.device)
    with wp.ScopedStream(_warp_stream(positions.device), sync_enter=False, sync_exit=False):
        wp.launch(_fit_frames, len(positions), inputs=[
            _from_torch(positions, dtype=wp.vec3), _from_torch(graph.edges[0]), _from_torch(graph.row_ptr),
            _from_torch(graph.rest_edge, dtype=wp.vec3), _from_torch(graph.rest_frame, dtype=wp.mat33),
            _from_torch(frames, dtype=wp.mat33)], device=wp.device_from_torch(positions.device))
    return frames


def local_frames_reference(positions: torch.Tensor, graph) -> torch.Tensor:
    """The same frames with torch.linalg.svd, in the dtype of the positions. For tests and for the CPU."""
    positions = positions.detach()
    source, target = graph.edges[0], graph.edges[1]
    current = positions[source] - positions[target]
    rest = graph.rest_edge.to(current.dtype)
    count = (graph.row_ptr[1:] - graph.row_ptr[:-1]).clamp_min(1).to(current.dtype)

    def total(value):
        return value.new_zeros((len(positions), value.shape[1])).index_add_(0, target, value)

    covariance = total((current[:, :, None] * rest[:, None, :]).flatten(1)).unflatten(1, (3, 3))
    covariance = covariance - total(current)[:, :, None] * total(rest)[:, None, :] / count[:, None, None]
    U, _, Vh = torch.linalg.svd(covariance)
    side = torch.linalg.det(U @ Vh).sign()
    rotation = torch.cat((U[:, :, :2], U[:, :, 2:] * side[:, None, None]), -1) @ Vh
    return rotation @ graph.rest_frame.to(current.dtype)
