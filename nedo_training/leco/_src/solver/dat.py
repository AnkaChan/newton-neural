from dataclasses import dataclass
import math

import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ..sim.state import CollisionSnapshot
from ..geometry.collision_kernels import _from_torch, _warp_stream
from .dat_kernels import project_positions, scale_gradient
from .launch import KernelCache


class _ProjectedUpdate(torch.autograd.Function):
    """Backpropagate through the proposal with fixed truncation scales."""

    @staticmethod
    def forward(ctx, proposal, projected, scales):
        ctx.save_for_backward(scales)
        return projected

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        scales, = ctx.saved_tensors
        result = torch.empty(gradient.shape, dtype=gradient.dtype, device=gradient.device)
        gradient = gradient.reshape(-1, 3).contiguous()
        with wp.ScopedStream(_warp_stream(result.device), sync_enter=False, sync_exit=False):
            wp.launch(scale_gradient, len(gradient), inputs=[_from_torch(gradient, dtype=wp.vec3),
                _from_torch(scales.reshape(-1)), _from_torch(result.reshape(-1, 3), dtype=wp.vec3)])
        return result, None, None


@dataclass(frozen=True)
class Projection:
    positions: torch.Tensor
    needs_refresh: torch.Tensor
    # Share of each vertex's displacement that DAT kept (1 = not cut). In incremental mode this is the
    # share of the update of this iteration.
    scales: torch.Tensor | None = None


# Smallest factor that one iteration writes into a per-vertex step scale. exp(-3) is also the largest
# decrease that the scale head itself can ask for in one iteration.
TRUNCATED_SCALE_FLOOR = 0.05


def truncated_log_scale(log_scale, scales):
    """Lower each vertex's step scale by the share of its update that DAT kept (no gradient)."""
    return log_scale + scales.detach().clamp_min(TRUNCATED_SCALE_FLOOR).log().to(log_scale.dtype).reshape(-1, 1)


class DAT:
    """Bound cumulative motion from the last collision-detection reference.

    The budget resets only when the solver refreshes the collision snapshot.
    """

    def __init__(self, model, *, query_radius=0.02, gamma=0.85, mode="reference"):
        if not math.isfinite(query_radius) or query_radius <= 0:
            raise ValueError("DAT query_radius must be finite and positive")
        if not math.isfinite(gamma) or not 0 < gamma < 1:
            raise ValueError("DAT gamma must lie strictly between zero and one")
        if model.rest.device.type != "cuda" or model.rest.dtype != torch.float32:
            raise ValueError("DAT requires CUDA float32 positions")
        if mode not in {"reference", "incremental"}:
            raise ValueError("DAT mode must be reference or incremental")
        # About two candidates per thread on a 1.5 million pair scene. Longer per-thread loops let a few
        # slow pairs hold a whole block, which more than doubled the kernel time on an L40.
        self.kernels = KernelCache(max_blocks=wp.get_device(str(model.rest.device)).sm_count * 16)
        self.mode = mode
        self.model = model
        self.query_radius = query_radius
        self.gamma = gamma
        self.empty_counts = model.rest.new_empty(0, dtype=torch.int32)

    @property
    def radius(self):
        return self.gamma * self.query_radius * 0.5

    def budget_exhausted(self, reference, positions):
        return ((positions.detach() - reference).norm(dim=-1) >= self.radius * (1 - 1e-6)).any(dim=-1)

    def _project(self, reference, current, proposed, faces, edges, contacts, pair_counts=None):
        origin = reference if self.mode == "reference" else current
        projected, scales, refresh = project_positions(
            reference, origin, proposed, faces, edges, contacts, self.gamma, self.radius,
            vertices_per_mesh=len(self.model.rest), incremental=self.mode == "incremental", cache=self.kernels,
            pair_counts=self.empty_counts if pair_counts is None else pair_counts)
        return Projection(_ProjectedUpdate.apply(proposed, projected, scales), refresh, scales)

    def project(self, snapshot: CollisionSnapshot, proposed: torch.Tensor, current=None, *, pair_counts=None) -> Projection:
        return self._project(snapshot.reference, current, proposed, self.model.faces, self.model.edges,
                             snapshot.contacts, pair_counts)


def project_batch(dat, snapshots, proposed, current=None):
    """Apply the same truncation rules to disjoint copies of one cloth topology."""
    from ..sim.contacts import CollisionInfo

    reference = torch.stack([s.reference for s in snapshots])
    with torch.no_grad():
        batch, vertices = proposed.shape[:2]
        model = dat.model
        offsets = torch.arange(batch, device=proposed.device)[:, None, None] * vertices
        faces = (model.faces[None] + offsets).flatten(0, 1)
        edges = (model.edges[None] + offsets).flatten(0, 1)
        pairs = CollisionInfo(*(torch.cat([getattr(s.contacts, name) + row * stride
                                           for row, s in enumerate(snapshots)])
                                for name, stride in (("vertex_ids", vertices), ("face_ids", len(model.faces)),
                                                     ("first_edge_ids", len(model.edges)), ("second_edge_ids", len(model.edges)))))
        reference = reference.flatten(0, 1)
    current = current.flatten(0, 1) if current is not None else None
    result = dat._project(reference, current, proposed.flatten(0, 1), faces, edges, pairs)
    return Projection(result.positions.reshape_as(proposed), result.needs_refresh, result.scales)
