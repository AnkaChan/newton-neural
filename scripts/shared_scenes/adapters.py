# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# Optional training backends have independent dependencies. Only load the requested backend.
# ruff: noqa: PLC0415
"""Read paired examples through the actual reduced replay and rigid maximal solver interfaces."""

import json

import numpy as np
from compile_scene import digest
from scene import TASKS, H, build, source


def read_split(folder, split):
    meta = json.loads((folder / "model.json").read_text())
    manifest = json.loads((folder / f"{split}.json").read_text())
    path = folder / f"{split}.npz"
    if (manifest["name"], manifest["split"], manifest["model"], manifest["sha256"]) != (
        folder.name,
        split,
        meta["model"],
        digest(path),
    ):
        raise ValueError(f"Bad split or checksum at {path}")
    return meta, np.load(path, allow_pickle=False)


def reduced_window(folder, network, device, ids, split="train", problem=None):
    """Select whole consecutive 12-step windows. Reuse a problem only for the same folder and split."""
    from asset_replay import RecordedProblem, RecordedWindow
    from embodied import A8_BUDGETS

    assert len(A8_BUDGETS) == 12
    _, a = read_split(folder, split)
    with a:
        if problem is None:
            problem = RecordedProblem(str(a["xml"]), int(a["nefc"].max()), len(ids), network, device)
            problem.shared_key = (folder, split, len(ids))
        if problem.shared_key != (folder, split, len(ids)) or problem.optimizer.weights is not network:
            raise ValueError("problem mismatch")
        if min(ids) < 0 or max(ids) >= len(a["counts"]):
            raise IndexError("window")
        return RecordedWindow(problem, a, np.asarray(ids))


def maximal_source(folder, split="train"):
    """Build the training runtime's Source, in origin-pose and COM-twist convention."""
    from leco._src.rigid.assets import Source

    meta, arrays = read_split(folder, split)
    with arrays as a:
        for path, sha in meta["assets"].items():
            if digest(source().parent.parent / path) != sha:
                raise ValueError(path)
        b = build(TASKS[folder.name], condense=True)
        if b.body_label != meta["body_names"]:
            raise ValueError("body order")
        # MuJoCo excludes two shapes on one welded body. Newton's explicit filter
        # can lose this relation when the empty link8 frame disappears.
        from record import load

        _, m = load(folder)
        welds = [m.body_weldid[i] for i in meta["body_ids"]] + [m.body_weldid[0]]
        for i, a_body in enumerate(b.shape_body):
            for j in range(i):
                b_body = b.shape_body[j]
                if a_body != b_body and welds[a_body] == welds[b_body]:
                    b.add_shape_collision_filter_pair(j, i)
        return Source(
            name=folder.name,
            kind="scene",
            builder=b,
            poses=a["poses"],
            twists=a["twists"],
            targets=a["targets"],
            armature=True,
            contact_radius=0.005,
            bodies=len(b.body_label),
            gravity=(0.0, 0.0, -9.81),
        )


class MaximalBatch:
    """An authored reset batch. No random mass, gain, target or speed changes."""

    def __init__(self, src, network, worlds, device, *, timestep=H):
        import newton
        import torch
        from leco._src.rigid import assets

        b = newton.ModelBuilder()
        for _ in range(worlds):
            b.add_world(src.builder)
        n = self.newton = b.finalize(device=device)
        m = assets.from_newton(n, device=device, timestep=timestep)
        dofs, _ = assets.dof_map(n)

        def dof(name):
            return torch.as_tensor(getattr(n, name).numpy()[dofs], device=device)

        m.dof_ke = dof("joint_target_ke")
        m.dof_kd = dof("joint_target_kd") + dof("joint_damping")
        m.dof_armature = dof("joint_armature")
        m.k_lin, m.k_ang, m.k_contact = [v.to(device) for v in assets.stiffness_rule(assets.world_mass(m))]
        m.contact_radius = src.contact_radius
        collider = assets.NewtonCollider(n, m, friction_cap=2.0)
        self.sim = assets.RigidSim(m, network, collider=collider)
        self.bank = [torch.as_tensor(a, device=device) for a in (src.poses, src.twists, src.targets)]

    def reset(self, frames):
        import torch
        from leco._src.rigid.assets import fresh_start, quat_rotate, quat_rotate_inv

        sim = self.sim
        m = sim.model
        if len(frames) != m.worlds or min(frames) < 0 or max(frames) >= len(self.bank[0]):
            raise IndexError("frame")
        idx = torch.as_tensor(frames, device=m.world.device)
        pose, twist, targets = [a[idx].flatten(0, 1) for a in self.bank]
        sim.q.copy_(pose[:, 3:])
        sim.x.copy_(pose[:, :3] + quat_rotate(sim.q, m.com))
        sim.v.copy_(twist[:, :3])
        sim.w.copy_(quat_rotate_inv(sim.q, twist[:, 3:]))
        m.dof_target.copy_(targets)
        sim.time.zero_()
        raw = fresh_start(sim, torch.ones_like(m.timestep, dtype=torch.bool))
        sim.prepare(raw_dof=raw)
        return sim


def paired_ids(folder, split, *, include_flagged):
    """Return matching window IDs for both consumers. Task failure alone never excludes an example."""
    _, a = read_split(folder, split)
    with a:
        seeds = a["seed"].reshape(-1, 12)
        assert np.all(seeds == seeds[:, :1])
        trials = json.loads((folder / "audit.json").read_text())
        excluded = [r["seed"] for r in trials if r["flags"]] if not include_flagged else []
        ids = np.flatnonzero(~np.isin(seeds[:, 0], excluded))
        return ids, ids * 12
