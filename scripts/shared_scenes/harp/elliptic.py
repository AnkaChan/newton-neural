# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Evaluate the captured elliptic MuJoCo subproblem in Torch without changing its friction law."""

from types import SimpleNamespace

import numpy as np
import torch
from harp.scene_io import restore_model


class ReducedBatch:
    """One native solve per frame with a dense batch view of the captured sparse or dense rows."""

    def __init__(self, ep, frames, device="cpu", dtype=torch.float64):
        if not len(frames) or min(frames) < 0 or max(frames) >= len(ep.times):
            raise IndexError("frame")

        def value(a):
            return torch.as_tensor(np.asarray(a), device=device, dtype=dtype)

        self.frames = np.asarray(frames)
        self.inputs = {k: value(v[ep.times[self.frames]]) for k, v in ep.raw.items()}
        self.mass = value([ep.mass(i) for i in frames])
        self.smooth = value([ep.field(i, "qfrc_smooth") for i in frames])
        self.acc_smooth = value([ep.field(i, "qacc_smooth") for i in frames])
        self.reference = value([ep.field(i, "qfrc_constraint") for i in frames])
        lengths = [ep.frames[i]["n"] for i in frames]
        n = max(lengths)
        self.width = n
        self.jac = value(
            [np.pad(ep.jacobian(i), ((0, n - size), (0, 0))) for i, size in zip(frames, lengths, strict=True)]
        )

        def rows(key):
            return value([np.pad(ep.field(i, key), (0, n - size)) for i, size in zip(frames, lengths, strict=True)])

        self.d = rows("efc_D")
        self.loss = rows("efc_frictionloss")
        self.aref = rows("efc_aref")
        self.kind = rows("efc_type")
        self.force_ref = rows("efc_force")
        self.zero_ref = rows("force_zero")
        addresses = []
        fr = []
        for world, k in enumerate(frames):
            c = ep.field(k, "contacts").reshape(-1, 22)
            c = c[c[:, 0] >= 0]
            assert np.all(c[:, 1] == 4)
            addresses.extend(world * n + c[:, 0].astype(int))
            fr.extend(c[:, 5:8])
        self.ids = torch.as_tensor(addresses, device=device, dtype=torch.long)[:, None] + torch.arange(4, device=device)
        self.fr = value(fr).reshape(-1, 3)
        self.mu = self.fr[:, 0] / np.sqrt(ep.spec["impratio"])
        assert torch.all(torch.isin(self.kind, self.kind.new_tensor([0, 1, 3, 7])))
        assert (self.kind == 7).sum() == self.ids.numel() and (self.kind.flatten()[self.ids] == 7).all()
        self.dt = ep.cfg["dt"]

    def evaluate(self, a):
        """Return cost, acceleration gradient and all native row forces. The cost omits the constant term."""
        r = (self.jac @ a.unsqueeze(-1)).squeeze(-1) - self.aref
        unconstrained = -self.d * r
        force = torch.where(self.kind == 1, unconstrained.clamp(-self.loss, self.loss), unconstrained.clamp_min(0))
        v = r.flatten()[self.ids]
        weight = self.d.flatten()[self.ids]
        normal = v[:, 0] * self.mu
        tangent = v[:, 1:] * self.fr
        length = torch.linalg.vector_norm(tangent, dim=1)
        bottom = self.mu * normal + length <= 0
        top = normal >= self.mu * length
        normal_force = weight[:, 0] * (length - v[:, 0]) / (1 + self.mu.square())
        shear = -normal_force[:, None] * self.fr * tangent / length.clamp_min(torch.finfo(a.dtype).eps)[:, None]
        middle = torch.cat([normal_force[:, None], shear], 1)
        cone = torch.where(top[:, None], 0.0, torch.where(bottom[:, None], -weight * v, middle))
        force = force.flatten().scatter(0, self.ids.flatten(), cone.flatten()).reshape_as(r)
        ma = (self.mass @ a.unsqueeze(-1)).squeeze(-1)
        residual = ma - self.smooth - (self.jac.transpose(1, 2) @ force.unsqueeze(-1)).squeeze(-1)
        # Dual value at the minimizing force. Envelope differentiation does not differentiate the force.
        f = force.detach()
        energy = ((0.5 * ma - self.smooth) * a).sum(1) - (
            f * (r + 0.5 * f / self.d.clamp_min(torch.finfo(a.dtype).tiny))
        ).sum(1)
        return energy, residual, force

    def validate(self):
        def error(actual, expected):
            return ((actual - expected).abs().amax(1) / expected.abs().amax(1).clamp_min(1)).max().item()

        saved = self.inputs["qacc"]
        _, _, force = self.evaluate(saved)
        _, _, zero = self.evaluate(torch.zeros_like(saved))
        applied = (self.jac.transpose(1, 2) @ self.force_ref.unsqueeze(-1)).squeeze(-1)
        a = (self.inputs["warm"] + 0.75).requires_grad_()
        cost, g, _ = self.evaluate(a)
        gradient = torch.autograd.grad(cost.sum(), a)[0]
        return np.array(
            [
                error(force, self.force_ref),
                error(zero, self.zero_ref),
                error(applied, self.reference),
                error(gradient, g),
                error((self.mass @ self.acc_smooth.unsqueeze(-1)).squeeze(-1), self.smooth),
            ]
        )

    def bind(self, ep, checkpoint, *, weights=None):
        """Bind the existing shared G2 network to this batch's topology and independent histories."""
        import warp as wp  # noqa: PLC0415
        from joint_optimizer import SharedJointOptimizer  # noqa: PLC0415

        m = restore_model(ep.root, ep.cfg)
        trees = {}
        for i, j in enumerate(m.jnt_type):
            trees.setdefault(int(m.body_rootid[m.jnt_bodyid[i]]), []).append(("free", "ball", "slide", "hinge")[int(j)])
        self.device = wp.get_device(str(self.mass.device))
        self.mj_model = m
        # Row support for the optional G2 articulation graph is read from the same dense Jacobian.
        counts = torch.tensor([ep.frames[i]["n"] for i in self.frames], device=self.mass.device, dtype=torch.int32)
        efc = SimpleNamespace(
            J=wp.from_torch(self.jac.float()),
            D=wp.from_torch(self.d.float()),
            J_rowadr=None,
            J_rownnz=None,
            J_colind=None,
        )
        self.mjw_data = SimpleNamespace(
            nworld=len(self.frames),
            njmax=self.width,
            nefc=wp.from_torch(counts),
            qpos=wp.from_torch(self.inputs["qpos"].float()),
            efc=efc,
        )
        opt = SharedJointOptimizer(
            list(trees.values()),
            checkpoint,
            width=128,
            mlp_width=192,
            absolute_scale=True,
            previous_scale=True,
            scale_by="embodiment",
            acceleration_scale=True,
        )
        if opt.weights.metadata.get("transfer"):
            raise ValueError("This adapter supports the shared joint G2 network only")
        if weights is not None:
            if weights.metadata != opt.weights.metadata:
                raise ValueError("G2 architecture mismatch")
            opt.weights = weights
        opt.bind(self)
        opt.frozen = torch.zeros(len(self.frames), dtype=torch.bool, device=self.mass.device)
        opt.initialize(self.inputs["qpos"].float())
        return opt
