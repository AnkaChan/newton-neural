# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the pose map independently using Newton FK and exercise the maximal energy with one learned iteration."""

from pathlib import Path

import newton
import numpy as np
import torch
import warp as wp
from adapters import MaximalBatch, maximal_source, read_split
from leco._src.nn.network import LearnedOptimizer
from leco._src.rigid.energy import contact_points
from scene import TASKS
from scipy.spatial.transform import Rotation


def fk(src, folder):

    n = src.builder.finalize(device="cpu")
    state = n.state()
    _meta, a = read_split(folder, "train")
    with a:
        q = a["qpos"]
        v = a["qvel"]
    width = src.targets.shape[1]
    assert n.joint_coord_count == q.shape[1] and n.joint_dof_count == v.shape[1]
    for j, p in enumerate(range(width, q.shape[1], 7)):
        k = width + 6 * j
        quat = q[:, p + 3 : p + 7][:, [1, 2, 3, 0]]
        q[:, p + 3 : p + 7] = quat
        rot = Rotation.from_quat(quat)
        v[:, k + 3 : k + 6] = rot.apply(v[:, k + 3 : k + 6])
        # Native free qvel references the origin. Newton's free velocity references the COM.
        body = int(n.joint_child.numpy()[np.flatnonzero(n.joint_q_start.numpy() == p)[0]])
        v[:, k : k + 3] += np.cross(v[:, k + 3 : k + 6], rot.apply(n.body_com.numpy()[body]))
    errs = []
    for i in range(0, len(q), 12):
        n.joint_q.assign(q[i])
        n.joint_qd.assign(v[i])
        newton.eval_fk(n, n.joint_q, n.joint_qd, state)
        pose = state.body_q.numpy()
        expected = src.poses[i]
        sign = np.sign((pose[:, 3:] * expected[:, 3:]).sum(-1, keepdims=True))
        errs.append(
            [
                abs(pose[:, :3] - expected[:, :3]).max(),
                abs(pose[:, 3:] - sign * expected[:, 3:]).max(),
                abs(state.body_qd.numpy() - src.twists[i]).max(),
            ]
        )
    print("FK", folder.name, np.max(errs, axis=0))
    assert np.all(np.max(errs, axis=0) < [3e-6, 3e-6, 3e-5])


def main(root, names):
    wp.init()
    torch.manual_seed(1228)
    net = LearnedOptimizer(
        width=192, vector_size=6, use_pin_feature=False, rigid_baseline=True, history_window=3, scale_split=True
    ).cuda()
    for name in names:
        folder = root / name
        src = maximal_source(folder)
        fk(src, folder)
        batch = MaximalBatch(src, net, 4, "cuda:0")
        starts = np.arange(0, len(src.poses), 12)
        worst = 0.0
        for frames in starts.reshape(-1, 4):
            sim = batch.reset(frames)
            c = sim.context.contacts
            a, b = contact_points(c, *sim.candidate)
            depth = c.margin - ((b - a) * c.normal).sum(-1)
            assert torch.isfinite(depth).all()
            worst = max(worst, float(depth.max()))
            after, valid = sim.iterate()
            assert valid.all() and torch.isfinite(sim.before).all(), (name, frames)
            after.sum().backward()
            assert any(p.grad is not None for p in net.parameters())
            assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
            net.zero_grad(set_to_none=True)
        print("MAXIMAL", name, len(starts), "peak depth (mm)", 1000 * worst)
        assert worst < 0.005, (name, worst)


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]), sys.argv[2:] or TASKS)
