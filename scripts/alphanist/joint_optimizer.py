# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Apply one shared rigid-style network to reduced joint nodes in the native MJWarp solve."""

import math

import articulation_graph as ag
import torch
import warp as wp
from embodied import BatchedOptimizer
from torch import nn
from transfer import bind_transfer, configure_transfer, encode_transfer, radial_direction

from newton_neural._src.nedo.network import NeDONetwork
from newton_neural.nedo import NeuralReducedOptimizer

# The bundled G2 displacement weights were trained at a fixed 5 ms substep.
_G2_TRAINING_DT = 0.005
_LEGACY_G2_REFERENCE = 1e-4 / _G2_TRAINING_DT**2
_SLOTS = {"free": (0, 1, 2, 3, 4, 5), "ball": (3, 4, 5), "hinge": (3,), "slide": (0,)}


class SharedJointOptimizer(BatchedOptimizer):
    """Keep state per tree and share all trainable parameters across joints and worlds."""

    def __init__(
        self,
        trees,
        checkpoint=None,
        *,
        width=192,
        mlp_width=None,
        scale_by="world",
        absolute_scale=False,
        previous_scale=False,
        log_rms=False,
        acceleration_scale=None,
        convert_g2=False,
        sender_decoder=None,
        hierarchy=None,
    ):
        g2 = absolute_scale and previous_scale and scale_by == "embodiment"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint else None
        if hierarchy is None:
            hierarchy = saved.get("hierarchy", "none") if saved else "none"
        if acceleration_scale is None:
            # Fresh G2 runs train directly in acceleration units. Replay preserves checkpoint units.
            acceleration_scale = g2 and (saved is None or saved.get("version") in (9, 10, 11, 12, 13))
        if acceleration_scale and not g2:
            raise ValueError("Acceleration scales require G2 with feedback and per-articulation absolute scales")
        if convert_g2 and (not acceleration_scale or checkpoint is None):
            raise ValueError("Conversion requires displacement G2 weights and acceleration scales")
        self.acceleration_scale = acceleration_scale
        legacy = convert_g2 or (saved is not None and saved.get("version") == 9)
        self.direct_log_feedback = acceleration_scale and not legacy
        if sender_decoder is None:
            sender_decoder = saved is not None and saved.get("version") in (11, 12, 13)
        if sender_decoder and not self.direct_log_feedback:
            raise ValueError("The sender decoder requires direct acceleration G2")
        if self.direct_log_feedback:
            self._initial_log_scale = 0.0
            self._carry_log_radius = None
            initial = 1.0
        else:
            initial = _LEGACY_G2_REFERENCE if acceleration_scale else 1e-4
            self._initial_log_scale = math.log(initial)
        if scale_by == "world" and (absolute_scale or previous_scale or log_rms):
            raise ValueError("The world baseline uses relative scales without optional inputs")
        if previous_scale and log_rms:
            raise ValueError("Choose one pair of articulation features")
        self.absolute_scale = absolute_scale
        self.previous_scale = previous_scale
        self.log_rms = log_rms
        inputs = 50 if previous_scale or log_rms else 48
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(394327)
            owners = [NeuralReducedOptimizer(tree, width=width) for tree in trees]
            super().__init__(owners, scale_by=scale_by, history_at_step_start="carry")
            del self.scales
            self.weights = NeDONetwork(
                48,
                width,
                6,
                2,
                history_window=3,
                mlp_width=mlp_width,
                initial_scale=initial,
                initial_rotational_scale=initial,
                # The shared two-output module requires a numeric ratio. The optimizer handles carry.
                scale_carry_ratio=math.inf if self.direct_log_feedback else 1e8,
                scale_response="log_reciprocal",
            )
            for head in (self.weights.direction_head, self.weights.scale_head):
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
            if absolute_scale:
                nn.init.constant_(self.weights.scale_head[-1].bias, self._initial_log_scale)
            if inputs > 48:
                # Match the baseline trunk at initialization, including the RNG stream.
                encoder = self.weights.input_encoder[0]
                encoder.weight = nn.Parameter(nn.functional.pad(encoder.weight.detach(), (0, inputs - 48)))
                encoder.in_features = self.weights.input_size = inputs
            if sender_decoder:
                # Allocate last to keep all shared tensors identical at initialization.
                self.weights.sender_decoder = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
            if hierarchy != "none":
                if not sender_decoder:
                    raise ValueError("An articulation graph requires the G2 sender")
                self.weights.articulation = ag.ArticulationGraph(hierarchy, width)
        self.pending_resets = None
        self.frozen = None
        self.budgets = None
        self.active = None
        self.weights.root_weights = "shared"
        self.weights.metadata = {
            "version": 7,
            "embodied": "joint",
            "layout": (inputs, width, self.weights.mlp_width, width, 6),
            "step_history": "carry",
            "scale_carry_ratio": 1e8,
            "log_rms": False,
            "normalization": "articulation",
            "scale_prediction": "relative",
            "weight_sharing": "all_joints",
            "graph_depth": 1,
        }
        if scale_by == "embodiment":
            self.weights.metadata.update(
                version=8,
                scale_prediction="absolute" if absolute_scale else "relative",
                scale_carry_ratio=None if absolute_scale and not previous_scale else 1e8,
                previous_scale=previous_scale,
                log_rms=log_rms,
            )
        if self.direct_log_feedback:
            self.weights.metadata.update(
                version=10,
                scale_units="acceleration",
                scale_feedback="10*tanh(ln(s)/10)",
                initial_log_scale=0.0,
                scale_carry_ratio=None,
            )
        elif acceleration_scale and not convert_g2:
            self.weights.metadata.update(version=9, scale_units="acceleration")
        if sender_decoder:
            self.weights.metadata.update(version=11, sender_decoder=True)
        if hierarchy != "none":
            self.weights.metadata.update(version=12, hierarchy=hierarchy, articulation_width=64)
        if saved is not None:
            if saved.get("version") == 13:
                configure_transfer(self.weights, **saved["transfer"])
            expected = {**self.weights.metadata, "root_weights": "shared", "scope": scale_by}
            if any(saved.get(k) != v for k, v in expected.items()):
                raise ValueError("Incompatible shared joint checkpoint")
            self.weights.load_state_dict(saved["network"], strict=True)
            if convert_g2:
                # The bias shift is a one-time change of units, independent of the runtime timestep.
                with torch.no_grad():
                    self.weights.scale_head[-1].bias.sub_(2 * math.log(_G2_TRAINING_DT))
                self.weights.metadata.update(version=9, scale_units="acceleration")

    def bind(self, solver):
        super().bind(solver)
        mj = solver.mj_model
        device = self.log.device
        batch = len(self.log)
        joints = [kind for e in self.embodiments for kind in e.joints]
        self.nodes = len(joints)
        self.constraint_data = solver.mjw_data
        self.sparse_rows = getattr(getattr(solver, "mjw_model", None), "is_sparse", False)
        self.dof_owner = torch.tensor(
            [i for i, e in enumerate(self.embodiments) for _ in range(e.nv)], device=device, dtype=torch.int32
        )
        # Native DOF order defines both the input scatter and the output gather.
        slots = [6 * j + slot for j, kind in enumerate(joints) for slot in _SLOTS[kind]]
        self.slots = torch.tensor(slots, device=device)
        self.padded = self.log.new_zeros(batch, 6 * self.nodes, 7)
        self.features = self.log.new_zeros(batch, self.nodes, self.weights.input_size)
        mask = self.log.new_zeros(6 * self.nodes)
        mask.index_fill_(0, self.slots, 1.0)
        self.features[:, :, 42:48].copy_(mask.reshape(self.nodes, 6))

        # RMS sees only real DOFs, grouped by tree and physical unit. A tree can lack a unit.
        keys = [2 * i + u for i, e in enumerate(self.embodiments) for u in e.units]
        groups = torch.tensor(keys, device=device)
        self.groups = groups.expand(batch, -1)
        self.counts = groups.bincount(minlength=2 * len(self.embodiments)).clamp_min(1).to(self.log.dtype)

        self.transfer = self.weights.metadata.get("transfer")
        local_only = self.transfer is not None and not hasattr(self.weights, "articulation")
        if self.scale_by == "embodiment" and not local_only:
            # Average the latent vectors inside each tree, using one shared decoder.
            ids = [i for i, e in enumerate(self.embodiments) for _ in e.joints]
            self.tree_ids = torch.tensor(ids, device=device)
            pool = self.log.new_zeros(len(self.embodiments), self.nodes)
            pool[self.tree_ids, torch.arange(self.nodes, device=device)] = 1
            self.pool = pool / pool.sum(1, keepdim=True)
            self.active_units = groups.bincount(minlength=len(self.counts)) > 0

        # The parent DOF of a joint's first DOF skips welded bodies and stays in the same tree.
        edges = [(j, j) for j in range(self.nodes)]
        for j, first in enumerate(mj.jnt_dofadr):
            parent = int(mj.dof_parentid[first])
            if parent >= 0:
                other = int(mj.dof_jntid[parent])
                edges.extend(((j, other), (other, j)))
        self.edges = edges
        edges = torch.tensor(sorted(edges, key=lambda e: e[1]), device=device)
        offsets = self.nodes * torch.arange(batch, device=device)
        self.source, self.target = (edges[None] + offsets[:, None, None]).flatten(0, 1).T.contiguous()
        self.inv_degree = self.target.bincount(minlength=batch * self.nodes).float().reciprocal()[:, None]

        if self.transfer:
            bind_transfer(self)

    def initialize(self, qpos):
        super().initialize(qpos)
        if hasattr(self.weights, "articulation"):
            graph = ag.adjacency(self.constraint_data, self.sparse_rows, self.dof_owner, len(self.embodiments))
            self.articulation_graph = (ag.mean(graph), *ag.hierarchy(graph, self.weights.articulation.mode))

    def sample_budgets(self, seed):
        self.frozen = torch.zeros(len(self.log), dtype=torch.bool, device=self.log.device)
        super().sample_budgets(seed)

    def reset(self, world_mask=None):
        if self.pending_resets is None:
            self.reset_now(world_mask)
        elif world_mask is None or not len(world_mask):
            self.pending_resets.fill_(True)
        else:
            mask = world_mask if torch.is_tensor(world_mask) else wp.to_torch(world_mask)
            self.pending_resets.logical_or_(mask[: len(self.log)].bool())

    def reset_now(self, world_mask):
        """Apply an episode reset when the trainer reaches the corresponding physical substep."""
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
        self.log.masked_fill_(invalid[:, None], self._initial_log_scale)

    def _sender_branch(self, encoded, messages):
        """Use the same G2 block for each branch. The receiver always keeps its original residual."""
        net = self.weights
        (block,) = net.blocks
        values = block.norm1(messages)
        mean = torch.zeros_like(encoded).index_add_(0, self.target, values[self.source]) * self.inv_degree
        hidden = encoded + block.projection(mean).float()
        return net.output_norm(hidden + block.mlp(block.norm2(hidden)).float())

    def forward(self, gradient):
        self.previous = gradient
        batch = len(gradient)
        if self.transfer:
            encode_transfer(self, gradient)
        else:
            tiny = torch.finfo(gradient.dtype).tiny
            zeros = gradient.new_zeros(batch, len(self.counts))
            peaks = zeros.scatter_reduce(1, self.groups, gradient.abs(), "amax").clamp_min(tiny)
            scaled = gradient / peaks.gather(1, self.groups)
            rms = peaks * (zeros.scatter_add(1, self.groups, scaled.square()) / self.counts).sqrt()
            if self.previous_scale or self.log_rms:
                if self.previous_scale:
                    # Restore empty slots for trees with only one active physical unit.
                    previous = self.log.detach()
                    if not self.direct_log_feedback:
                        previous = (previous - self._initial_log_scale) / math.log(10)
                    units = zeros.index_copy(1, self._selection, previous)
                else:
                    units = torch.where(self.active_units, rms.log10(), 0.0)
                feedback = 10 * torch.tanh(units / 10)
                self.features[:, :, 48:].copy_(feedback.view(batch, -1, 2).index_select(1, self.tree_ids))
            rms = rms.gather(1, self.groups).clamp_min(tiny)
            pairs = torch.stack((self.history[..., 0] / rms.unsqueeze(-1), self.history[..., 1]), -1)
            values = torch.cat(((gradient / rms).unsqueeze(-1), pairs.flatten(2)), 2)
            self.padded.index_copy_(1, self.slots, 10 * torch.tanh(values / 10))
            self.features[:, :, :42].view(batch, self.nodes, 7, 6).copy_(
                self.padded.view(batch, self.nodes, 6, 7).transpose(2, 3)
            )
        net = self.weights
        features = self.features.flatten(0, 1)
        # Native and replayed training worlds all share this network, including the optional sender.
        if hasattr(net, "sender_decoder"):
            encoded = net.input_encoder(features).float()
            direction_hidden = self._sender_branch(encoded, net.sender_decoder(encoded))
            scale_hidden = self._sender_branch(encoded, encoded)
        else:
            scale_hidden = direction_hidden = net.trunk(features, self.source, self.target, self.inv_degree)
        if hasattr(net, "articulation"):
            joint = torch.cat((direction_hidden, scale_hidden), dim=-1).view(batch, self.nodes, -1)
            pooled = self.pool.expand(batch, -1, -1).bmm(joint)
            direction_delta, scale_delta = net.articulation(pooled, self.articulation_graph)
            direction_hidden = direction_hidden + direction_delta.index_select(1, self.tree_ids).flatten(0, 1)
            scale_hidden = scale_hidden + scale_delta.index_select(1, self.tree_ids).flatten(0, 1)
        logits = net.direction_head(direction_hidden).view(batch, self.nodes, 6)
        if self.transfer and self.transfer["radial"]:
            direction = radial_direction(logits, self.features[:, :, 42:48]).flatten(1).index_select(1, self.slots)
        else:
            direction = logits.flatten(1).index_select(1, self.slots).tanh()
        nodes = scale_hidden.view(batch, self.nodes, -1)
        if self.transfer and self.transfer["joint_scale"]:
            raw = net.scale_head(nodes).flatten(1).index_select(1, self._selection)
        elif self.scale_by == "embodiment":
            pooled = torch.bmm(self.pool.expand(batch, -1, -1), nodes)
            raw = net.scale_head(pooled).flatten(1).index_select(1, self._selection)
        else:
            raw = net.scale_head(nodes.mean(1)).index_select(1, self._selection)
        if self.absolute_scale:
            return direction, raw
        # Preserve the unit derivative at zero for the initially zero scale decoder.
        response = torch.log1p(torch.log1p(torch.where(raw >= 0, raw, -raw)))
        return direction, self.log + torch.where(raw >= 0, response, -response)
