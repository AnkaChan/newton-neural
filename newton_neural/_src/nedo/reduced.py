# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Embodiment proposals in tangent coordinates. The solver owns the coupled objective and line search."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import warp as wp
from torch import Tensor, nn

from .network import SOFT_CLIP
from .optimizer import NeDOStateData, NeuralDynamicsOptimizer

if TYPE_CHECKING:
    from ..solvers.solver_nedo_reduced import SolverNeDOReduced

_START = math.log(1e-4)
_RADIUS = math.log(1e8)
# Zero indexes translations, one indexes rotations.
_UNITS = {"ball": (1, 1, 1), "hinge": (1,), "slide": (0,), "free": (0, 0, 0, 1, 1, 1)}


def _rotate(q: Tensor, vectors: Tensor, inverse: bool = False) -> Tensor:
    """Rotate a batch of vectors by native wxyz quaternions."""
    u, w = q[:, None, 1:], q[:, None, :1]
    t = 2 * torch.linalg.cross(u, vectors)
    return vectors + (-w if inverse else w) * t + torch.linalg.cross(u, t)


def _mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class _Branch(nn.Module):
    """One neighbor-mean block with the A8 hidden width and a typed direction head."""

    def __init__(self, width, size):
        super().__init__()
        self.encode = _mlp(7 * size, width, width)
        self.norm = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.update = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.output_norm = nn.LayerNorm(width)
        self.direction = _mlp(width, width, size)
        nn.init.zeros_(self.direction[-1].weight)
        nn.init.zeros_(self.direction[-1].bias)

    def forward(self, features, adjacency=None):
        x = self.encode(features)
        neighbors = self.norm(x)
        if adjacency is not None:
            neighbors = adjacency @ neighbors
        x = x + self.projection(neighbors)
        hidden = self.output_norm(x + self.update(x))
        return hidden, self.direction(hidden).tanh()


class NeuralReducedOptimizer(NeuralDynamicsOptimizer):
    """One robot, articulation or independent body's reduced-coordinate optimizer.

    Derive a class for each embodiment and implement forward. Use a distinct instance per tree.
    Instances may share PyTorch layers. Each instance keeps its own history for each world.

    Args:
        joints: Joint types in native order. A free joint must be the root.
        width: Size of each node embedding used by the shared scale head.
    """

    def __init__(self, joints: Sequence[str], *, width: int = 256) -> None:
        super().__init__()
        self.joints = tuple(joints)
        if not self.joints or any(k not in _UNITS for k in self.joints) or "free" in self.joints[1:]:
            raise ValueError("Expected hinge, slide, ball or a leading free joint")
        self.width = width
        self.units = tuple(unit for kind in self.joints for unit in _UNITS[kind])
        self.active_units = tuple(sorted(set(self.units)))
        self.nv = len(self.units)
        self.nq = self.nv + sum(j in ("ball", "free") for j in self.joints)
        self._data = NeDOStateData()

    def bind(self, solver: SolverNeDOReduced) -> None:
        """Allocate one independent history of three gradient and update pairs per tangent DOF."""
        self.solver = solver
        device = wp.device_to_torch(solver.device)
        self.groups = torch.tensor([self.active_units.index(i) for i in self.units], device=device)
        self.counts = torch.tensor([self.units.count(i) for i in self.active_units], device=device)
        self.history = torch.zeros((solver.mjw_data.nworld, self.nv, 3, 2), device=device)
        self._frames = []
        q = v = 0
        for kind in self.joints:
            angular = kind in ("ball", "free")
            if angular:
                offset = 3 if kind == "free" else 0
                frame = self.history.new_zeros((len(self.history), 4))
                frame[:, 0] = 1
                self._frames.append((q + offset, v + offset, frame))
            v += len(_UNITS[kind])
            q += len(_UNITS[kind]) + int(angular)

    def initialize(self, data: NeDOStateData) -> None:
        """Transport both angular history channels into each free or ball joint's new local frame."""
        for q, v, previous in self._frames:
            frame = data.joint_q[:, q : q + 4]
            history = self.history[:, v : v + 3]
            vectors = history.flatten(2).transpose(1, 2)
            moved = _rotate(frame, _rotate(previous, vectors), inverse=True)
            history.copy_(moved.transpose(1, 2).reshape(-1, 3, 3, 2))
            previous.copy_(frame)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Map [world, DOF, 7] features to [world, node, width] embeddings and [world, DOF] unitless directions."""
        raise NotImplementedError

    def iterate(self, data: NeDOStateData, clear_history: bool) -> Tensor:
        """Normalize force and torque separately and propose a direction for this embodiment."""
        if clear_history:
            self.history.zero_()
        gradient = data.joint_gradient
        history = self.history
        index = self.groups.expand_as(gradient)
        zeros = gradient.new_zeros((len(gradient), len(self.counts)))
        peaks = zeros.scatter_reduce(1, index, gradient.abs(), "amax").clamp_min(torch.finfo(gradient.dtype).tiny)
        scaled = gradient / peaks.gather(1, index)
        rms = peaks * (zeros.scatter_add(1, index, scaled.square()) / self.counts).sqrt()
        rms = rms.gather(1, index).clamp_min(torch.finfo(gradient.dtype).tiny)
        previous = history[..., 0] / rms.unsqueeze(-1)
        pairs = torch.stack((previous, history[..., 1]), dim=-1).flatten(2)
        features = torch.cat(((gradient / rms).unsqueeze(-1), pairs), dim=-1)
        self._gradient = gradient
        self.embedding, direction = self(SOFT_CLIP * torch.tanh(features / SOFT_CLIP))
        if (
            direction.shape != gradient.shape
            or self.embedding.ndim != 3
            or self.embedding.shape[0] != len(gradient)
            or self.embedding.shape[-1] != self.width
            or not self.embedding.shape[1]
        ):
            raise ValueError("Reduced optimizer returned an invalid direction or embedding shape")
        return direction

    def commit(self, applied: Tensor) -> None:
        """Store the actual displacement divided by the scale used to propose it."""
        self.history[:, :, 2].copy_(self.history[:, :, 1])
        self.history[:, :, 1].copy_(self.history[:, :, 0])
        self.history[:, :, 0, 0].copy_(self._gradient)
        self.history[:, :, 0, 1].copy_(applied)

    def reset(self, world_mask=None) -> None:
        """Clear all history or only selected worlds. Ignore Newton's last global-world entry."""
        if world_mask is None or not len(world_mask):
            self.history.zero_()
        else:
            mask = world_mask if torch.is_tensor(world_mask) else wp.to_torch(world_mask)
            self.history.masked_fill_(mask[: len(self.history), None, None, None].bool(), 0.0)


class NeDOFranka(NeuralReducedOptimizer):
    """Fixed-base Franka with seven hinges and two finger slides. New direction heads start at zero."""

    def __init__(self, *, width: int = 256) -> None:
        super().__init__(["hinge"] * 7 + ["slide"] * 2, width=width)
        self.network = _Branch(width, 1)
        adj = torch.eye(9)
        for i, j in enumerate([0, 1, 2, 3, 4, 5, 6, 6], 1):
            adj[i, j] = adj[j, i] = 1.0
        self.register_buffer("adjacency", adj / adj.sum(-1, keepdim=True))

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Exchange one mean message along each arm and finger edge."""
        hidden, direction = self.network(features, self.adjacency)
        return hidden, direction.squeeze(-1)


class NeDOFreeBody(NeuralReducedOptimizer):
    """One free root, including a root constrained by soft weld rows. Share layers via share_with."""

    def __init__(self, *, width: int = 256, share_with: NeDOFreeBody | None = None) -> None:
        super().__init__(["free"], width=width)
        if share_with is not None and share_with.width != width:
            raise ValueError("Shared free-body widths must agree")
        self.network = _Branch(width, 6) if share_with is None else share_with.network

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Encode all six tangent entries in one node."""
        hidden, direction = self.network(features.reshape(-1, 1, 42))
        return hidden, direction.squeeze(1)


class NeDOHinge(NeuralReducedOptimizer):
    """An independent revolute joint with only an angular channel, such as a door hinge."""

    def __init__(self, *, width: int = 256) -> None:
        super().__init__(["hinge"], width=width)
        self.network = _Branch(width, 1)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Return one angular direction and its embedding."""
        hidden, direction = self.network(features)
        return hidden, direction.squeeze(-1)


class NeDOReduced(nn.Module):
    """Combine reduced optimizers in native tree order for SolverNeDOReduced.

    Args:
        embodiments: One independent optimizer per moving tree. All must use the same embedding width.
        scale_by: "embodiment" pools over each owner. "world" pools over all nodes in a world.
        history_at_step_start: "clear", "keep_scale" or "carry". Physical warm starts are independent.
    """

    acceleration_scale = False
    _initial_log_scale = _START
    _carry_log_radius: float | None = _RADIUS

    def __init__(
        self,
        embodiments: Sequence[NeuralReducedOptimizer],
        *,
        scale_by: str = "embodiment",
        history_at_step_start: str = "clear",
    ) -> None:
        super().__init__()
        if not embodiments or not all(isinstance(e, NeuralReducedOptimizer) for e in embodiments):
            raise TypeError("Provide one NeuralReducedOptimizer per tree")
        if len(set(map(id, embodiments))) != len(embodiments):
            raise ValueError("Share weights, never optimizer instances")
        if len({e.width for e in embodiments}) != 1:
            raise ValueError("All embedding widths must agree")
        if scale_by not in ("embodiment", "world") or history_at_step_start not in ("clear", "keep_scale", "carry"):
            raise ValueError("Invalid reduced scale or history setting")
        self.embodiments = nn.ModuleList(embodiments)
        self.scale_by = scale_by
        self.history_at_step_start = history_at_step_start
        width = embodiments[0].width
        self.scales = _mlp(width, width, 2)
        nn.init.zeros_(self.scales[-1].weight)
        nn.init.zeros_(self.scales[-1].bias)
        keys = [(i if scale_by == "embodiment" else 0, u) for i, e in enumerate(embodiments) for u in e.units]
        groups = sorted(set(keys))
        self.register_buffer("_selection", torch.tensor([2 * i + u for i, u in groups]), persistent=False)
        self.register_buffer("scale_groups", torch.tensor([groups.index(k) for k in keys]), persistent=False)

    def get_extra_state(self) -> dict:
        """Save the coordinate convention and parameter sharing alongside the weights."""
        first_owner = {}
        owners = []
        for index, owner in enumerate(self.embodiments):
            shared = tuple(first_owner.setdefault(id(p), index) for p in owner.parameters())
            owners.append((type(owner).__name__, owner.joints, shared))
        return {"scale_by": self.scale_by, "owners": owners}

    def set_extra_state(self, state: dict) -> None:
        """Prevent silent reassignment of independently trained parameters to a shared layer."""
        if state != self.get_extra_state():
            raise ValueError("Incompatible scale scope, embodiment order or parameter sharing")

    def bind(self, solver: SolverNeDOReduced) -> None:
        """Check joint order and tree boundaries before binding the owners to the simulator."""
        import mujoco

        mj = solver.mj_model
        kinds = tuple(int(getattr(mujoco.mjtJoint, "mjJNT_" + j.upper())) for e in self.embodiments for j in e.joints)
        if kinds != tuple(mj.jnt_type) or sum(e.nv for e in self.embodiments) != mj.nv:
            raise ValueError("Embodiments must cover all native joints in order")
        roots = mj.body_rootid[mj.jnt_bodyid]
        start = 0
        seen = set()
        for e in self.embodiments:
            if e.solver is not None and e.solver is not solver:
                raise ValueError("Use separate optimizer instances for different solvers")
            end = start + len(e.joints)
            if len(set(roots[start:end])) != 1 or roots[start] in seen:
                raise ValueError("Each optimizer must own exactly one complete moving tree")
            seen.add(roots[start])
            e._qstart = int(mj.jnt_qposadr[start])
            e._vstart = int(mj.jnt_dofadr[start])
            start = end
        device = wp.device_to_torch(solver.device)
        self.to(device)
        self.log = torch.full((solver.mjw_data.nworld, len(self._selection)), self._initial_log_scale, device=device)
        self._clear_history = True
        for e in self.embodiments:
            e.bind(solver)

    def initialize(self, qpos: Tensor) -> None:
        """Start the neural history for a new native solve."""
        self._clear_history = self.history_at_step_start != "carry"
        if self.history_at_step_start == "clear":
            self.log.fill_(self._initial_log_scale)
        elif self._carry_log_radius is not None:
            radius = self._carry_log_radius
            self.log.clamp_(self._initial_log_scale - radius, self._initial_log_scale + radius)
        for e in self.embodiments:
            e._data.joint_q = qpos[:, e._qstart : e._qstart + e.nq]
            e.initialize(e._data)

    def forward(self, gradient: Tensor) -> tuple[Tensor, Tensor]:
        """Read every direction at the same iterate. Return one vector and the active log scales per world."""
        directions = []
        nodes = []
        for e in self.embodiments:
            e._data.joint_gradient = gradient[:, e._vstart : e._vstart + e.nv]
            directions.append(e.iterate(e._data, self._clear_history))
            nodes.append(e.embedding)
        self._clear_history = False
        if self.scale_by == "world":
            pooled = torch.cat(nodes, 1).mean(1, keepdim=True)
        else:
            pooled = torch.stack([h.mean(1) for h in nodes], 1)
        raw = self.scales(pooled).flatten(1).index_select(1, self._selection)
        # Preserve the nonzero derivative at zero.
        magnitude = torch.where(raw >= 0, raw, -raw)
        response = torch.log1p(torch.log1p(magnitude))
        return torch.cat(directions, 1), self.log + torch.where(raw >= 0, response, -response)

    def commit(self, applied: Tensor, logs: Tensor, reject: Tensor) -> None:
        """Keep only accepted steps. Rejected worlds lose their neural history."""
        self.commit_direct(applied, logs)
        self.reset(reject)

    def commit_direct(self, applied: Tensor, logs: Tensor) -> None:
        """Record the realized step when all worlds accept their update."""
        self.log.copy_(logs)
        for e in self.embodiments:
            e.commit(applied[:, e._vstart : e._vstart + e.nv])

    def reset(self, world_mask=None) -> None:
        """Reset the shared or local scales and the history of the same worlds on all owners."""
        if world_mask is None or not len(world_mask):
            self.log.fill_(self._initial_log_scale)
        else:
            mask = world_mask if torch.is_tensor(world_mask) else wp.to_torch(world_mask)
            self.log.masked_fill_(mask[: len(self.log), None].bool(), self._initial_log_scale)
        for e in self.embodiments:
            e.reset(world_mask)
