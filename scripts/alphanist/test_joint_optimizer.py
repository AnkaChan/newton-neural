# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check shared weights, topology, history and packing across distinct MuJoCo trees."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import warp as wp
from joint_optimizer import SharedJointOptimizer


def build(trees, checkpoint=None):
    import mujoco

    bodies = []
    for tree in trees:
        bodies.extend(f'<body><joint type="{kind}"/><geom type="sphere" size="0.05"/>' for kind in tree)
        bodies.append("</body>" * len(tree))
    mj = mujoco.MjModel.from_xml_string("<mujoco><worldbody>" + "".join(bodies) + "</worldbody></mujoco>")
    net = SharedJointOptimizer(trees, checkpoint)
    net.bind(SimpleNamespace(device=wp.get_device("cpu"), mj_model=mj, mjw_data=SimpleNamespace(nworld=2)))
    q = torch.tensor(mj.qpos0, dtype=torch.float32).repeat(2, 1)
    net.initialize(q)
    return net, q


class TestSharedJoint(unittest.TestCase):
    def test_scatter_and_mask(self):
        net, _ = build([("free",), ("hinge", "hinge", "slide"), ("ball",)])
        self.assertEqual(net.counts.tolist(), [3, 3, 1, 2, 1, 3])
        self.assertEqual(net.slots.tolist(), [0, 1, 2, 3, 4, 5, 9, 15, 18, 27, 28, 29])
        self.assertEqual(net.log.shape, (2, 2))
        self.assertEqual(sum(p.numel() for p in net.parameters()), sum(p.numel() for p in net.weights.parameters()))
        g = torch.ones(2, 12)
        g[0, 6:9] = torch.tensor([3, 4, 20])
        g[1] = 0
        with torch.no_grad():
            net.weights.direction_head[-1].bias.copy_(torch.arange(6) * 0.1)
        direction, logs = net(g)
        expected = 10 * torch.tanh(torch.tensor([3, 4]) / math.sqrt(12.5) / 10)
        torch.testing.assert_close(net.features[0, 1:3, 3], expected)
        torch.testing.assert_close(net.features[0, 3, 0], 10 * torch.tensor(0.1).tanh())
        self.assertTrue((net.features[1, :, :42] == 0).all())
        self.assertEqual(net.features[1, :, 42:].flatten().nonzero().flatten().tolist(), net.slots.tolist())
        torch.testing.assert_close(direction[0], ((net.slots % 6) * 0.1).tanh())
        self.assertTrue((net.source // 5 == net.target // 5).all())
        self.assertEqual(set(net.source[net.target == 2].tolist()), {1, 2, 3})
        self.assertEqual(set(net.source[net.target == 0].tolist()), {0})
        (direction.sum() + logs.sum()).backward()
        torch.testing.assert_close(net.weights.scale_head[-1].bias.grad, torch.full((2,), 2.0))

    def test_history_and_transfer(self):
        net, q = build([("free", "hinge", "ball")])
        net.history[:, [3, 6, 7]] = 1
        q[0, 8:12] = torch.tensor([1, 0, 0, 1]) / math.sqrt(2)
        net.initialize(q)
        torch.testing.assert_close(net.history[0, 8], -torch.ones(3, 2))
        torch.testing.assert_close(net.history[0, [3, 6]], torch.ones(2, 3, 2))
        net.reset(torch.tensor([False, True]))
        self.assertEqual(net.history[1].count_nonzero(), 0)
        with TemporaryDirectory() as path:
            ckpt = Path(path) / "joint.pt"
            torch.save(
                {
                    **net.weights.metadata,
                    "network": net.weights.state_dict(),
                    "scope": "world",
                    "root_weights": "shared",
                },
                ckpt,
            )
            other, _ = build([("hinge",), ("hinge",)], ckpt)
            d, l = other(torch.ones(2, 2))
            self.assertEqual(d.shape, (2, 2))
            self.assertEqual(l.shape, (2, 1))
            self.assertEqual(other._selection.tolist(), [1])
            torch.testing.assert_close(other.weights.state_dict(), net.weights.state_dict())
