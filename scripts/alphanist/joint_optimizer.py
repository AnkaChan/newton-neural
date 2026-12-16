# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Apply one shared rigid-style network to reduced joint nodes in the native MJWarp solve."""

import math

import torch
import warp as wp
from embodied import DirectOptimizer
from torch import nn

from newton_neural._src.nedo.network import NeDONetwork
from newton_neural.nedo import NeuralReducedOptimizer

_SLOTS = {"free": (0, 1, 2, 3, 4, 5), "ball": (3, 4, 5), "hinge": (3,), "slide": (0,)}


class SharedJointOptimizer(DirectOptimizer):
    """Keep state per tree and share all trainable parameters across joints and worlds."""

    def __init__(self, trees, checkpoint=None, *, width=192):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(394327)
            owners = [NeuralReducedOptimizer(tree, width=width) for tree in trees]
            super().__init__(owners, scale_by="world", history_at_step_start="carry")
            del self.scales
            self.weights = NeDONetwork(
                48,
                width,
                6,
                2,
                history_window=3,
                initial_rotational_scale=1e-4,
                scale_carry_ratio=1e8,
                scale_response="log_reciprocal",
            )
            for head in (self.weights.direction_head, self.weights.scale_head):
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
        self.frozen = None
        self.budgets = None
        self.active = None
        self.weights.root_weights = "shared"
        self.weights.metadata = {
            "version": 7,
            "embodied": "joint",
            "layout": (48, width, 4 * width, width, 6),
            "step_rule": "direct",
            "step_history": "carry",
            "scale_carry_ratio": 1e8,
            "log_rms": False,
            "normalization": "articulation",
            "scale_prediction": "relative",
            "weight_sharing": "all_joints",
            "graph_depth": 1,
        }
        if checkpoint:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            expected = {**self.weights.metadata, "root_weights": "shared", "scope": "world"}
            if any(saved.get(k) != v for k, v in expected.items()):
                raise ValueError("Incompatible shared joint checkpoint")
            self.weights.load_state_dict(saved["network"], strict=True)

    def bind(self, solver):
        super().bind(solver)
        mj = solver.mj_model
        device = self.log.device
        batch = len(self.log)
        joints = [kind for e in self.embodiments for kind in e.joints]
        self.nodes = len(joints)
        # Native DOF order defines both the input scatter and the output gather.
        slots = [6 * j + slot for j, kind in enumerate(joints) for slot in _SLOTS[kind]]
        self.slots = torch.tensor(slots, device=device)
        self.padded = self.log.new_zeros(batch, 6 * self.nodes, 7)
        self.features = self.log.new_zeros(batch, self.nodes, 48)
        mask = self.log.new_zeros(6 * self.nodes)
        mask.index_fill_(0, self.slots, 1.0)
        self.features[:, :, 42:].copy_(mask.reshape(self.nodes, 6))

        # RMS sees only real DOFs, grouped by tree and physical unit. A tree can lack a unit.
        keys = [2 * i + u for i, e in enumerate(self.embodiments) for u in e.units]
        groups = torch.tensor(keys, device=device)
        self.groups = groups.expand(batch, -1)
        self.counts = groups.bincount(minlength=2 * len(self.embodiments)).clamp_min(1).to(self.log.dtype)

        # The parent DOF of a joint's first DOF skips welded bodies and stays in the same tree.
        edges = [(j, j) for j in range(self.nodes)]
        for j, first in enumerate(mj.jnt_dofadr):
            parent = int(mj.dof_parentid[first])
            if parent >= 0:
                other = int(mj.dof_jntid[parent])
                edges.extend(((j, other), (other, j)))
        edges = torch.tensor(sorted(edges, key=lambda e: e[1]), device=device)
        offsets = self.nodes * torch.arange(batch, device=device)
        self.source, self.target = (edges[None] + offsets[:, None, None]).flatten(0, 1).T.contiguous()
        self.inv_degree = self.target.bincount(minlength=batch * self.nodes).float().reciprocal()[:, None]

    def sample_budgets(self, seed):
        self.frozen = torch.zeros(len(self.log), dtype=torch.bool, device=self.log.device)
        super().sample_budgets(seed)

    def reset(self, world_mask=None):
        super().reset(world_mask)
        if self.frozen is not None:
            if world_mask is None or not len(world_mask):
                self.frozen.zero_()
            else:
                mask = world_mask if torch.is_tensor(world_mask) else wp.to_torch(world_mask)
                self.frozen.masked_fill_(mask[: len(self.log)].bool(), False)

    def freeze_invalid(self, invalid):
        # Keep the original iteration budget until the native rollout resets this world.
        self.frozen.logical_or_(invalid)
        self.active.logical_and_(~invalid)
        self.history.masked_fill_(invalid[:, None, None, None], 0.0)
        self.log.masked_fill_(invalid[:, None], math.log(1e-4))

    def forward(self, gradient):
        self.previous = gradient
        batch = len(gradient)
        tiny = torch.finfo(gradient.dtype).tiny
        zeros = gradient.new_zeros(batch, len(self.counts))
        peaks = zeros.scatter_reduce(1, self.groups, gradient.abs(), "amax").clamp_min(tiny)
        scaled = gradient / peaks.gather(1, self.groups)
        rms = peaks * (zeros.scatter_add(1, self.groups, scaled.square()) / self.counts).sqrt()
        rms = rms.gather(1, self.groups).clamp_min(tiny)
        pairs = torch.stack((self.history[..., 0] / rms.unsqueeze(-1), self.history[..., 1]), -1)
        values = torch.cat(((gradient / rms).unsqueeze(-1), pairs.flatten(2)), 2)
        self.padded.index_copy_(1, self.slots, 10 * torch.tanh(values / 10))
        self.features[:, :, :42].view(batch, self.nodes, 7, 6).copy_(
            self.padded.view(batch, self.nodes, 6, 7).transpose(2, 3)
        )
        net = self.weights
        hidden = net.trunk(self.features.view(-1, 48), self.source, self.target, self.inv_degree)
        direction = net.direction_head(hidden).view(batch, -1).index_select(1, self.slots).tanh()
        pooled = hidden.view(batch, self.nodes, -1).mean(1)
        raw = net.scale_head(pooled).index_select(1, self._selection)
        # Preserve the unit derivative at zero for the initially zero scale decoder.
        response = torch.log1p(torch.log1p(torch.where(raw >= 0, raw, -raw)))
        return direction, self.log + torch.where(raw >= 0, response, -response)
