# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify reduced input normalization and the maps from padded channels back to real joints."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import warp as wp
from joint_optimizer import SharedJointOptimizer
from transfer import configure_transfer, encode_transfer, radial_direction, soft_rms


def bind(hierarchy="component", **changes):
    import mujoco

    trees = [("free", "hinge", "slide"), ("ball",)]
    fragment = '<geom type="sphere" size=".1"/>'
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody><body><freejoint/>{fragment}<body><joint/>{fragment}<body><joint type="slide"/>{fragment}'
        f'</body></body></body><body><joint type="ball"/>{fragment}</body></worldbody></mujoco>'
    )
    kwargs = {"width": 32, "mlp_width": 48, "absolute_scale": True, "previous_scale": True, "scale_by": "embodiment"}
    net = SharedJointOptimizer(trees, **kwargs, sender_decoder=True, hierarchy=hierarchy)
    configure_transfer(net.weights, **changes)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "test.pt"
        torch.save(
            dict(**net.weights.metadata, root_weights="shared", scope="embodiment", network=net.weights.state_dict()),
            path,
        )
        net = SharedJointOptimizer(trees, path, **kwargs)
    net.bind(SimpleNamespace(device=wp.get_device("cpu"), mj_model=model, mjw_data=SimpleNamespace(nworld=1)))
    return net, torch.tensor(model.qpos0, dtype=torch.float32)[None]


class TestReducedTransfer(unittest.TestCase):
    @torch.no_grad()
    def test_f5_locality(self):
        import mujoco

        # A perturbation can travel one edge through RMS and another through the sender.
        link = '<body><joint/><geom type="sphere" size=".1"/>'
        chain = link * 5 + "</body>" * 5
        model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{chain}{chain}</worldbody></mujoco>")
        settings = {"radial": True, "raw_feedback": True, "joint_scale": True, "ring": True, "raw_log": True}
        local, _ = bind(hierarchy="none", **settings)
        control, _ = bind(**settings)
        self.assertFalse(hasattr(local.weights, "articulation"))
        self.assertFalse(hasattr(local, "pool"))
        for key, tensor in local.weights.state_dict().items():
            torch.testing.assert_close(tensor, control.weights.state_dict()[key], rtol=0, atol=0)
        opt = SharedJointOptimizer(
            [("hinge",) * 5] * 2,
            width=32,
            mlp_width=48,
            scale_by="embodiment",
            absolute_scale=True,
            previous_scale=True,
            sender_decoder=True,
        )
        opt.weights = local.weights
        opt.bind(SimpleNamespace(device=wp.get_device("cpu"), mj_model=model, mjw_data=SimpleNamespace(nworld=1)))
        # Fresh heads are zero. Exercise both branches with nonzero parameters.
        generator = torch.Generator().manual_seed(43)
        for head in (opt.weights.direction_head, opt.weights.scale_head):
            head[-1].weight.normal_(generator=generator)
        g = torch.ones(1, 10)
        before = opt(g.clone())
        g[0, 0] = 100
        after = opt(g)
        for x, y in zip(before, after, strict=True):
            self.assertEqual(x.shape, (1, 10))
            self.assertFalse(torch.equal(x[:, 1], y[:, 1]))
            torch.testing.assert_close(x[:, 3:], y[:, 3:], rtol=0, atol=0)

    def test_raw_log_ablation(self):
        raw, _ = bind(raw_log=True, ring=True)
        soft, _ = bind(ring=True)
        g = torch.full((1, 11), 1e-8)
        d1, mag1 = soft_rms(raw, g)
        d2, mag2 = soft_rms(soft, g)
        torch.testing.assert_close(d1, d2)
        self.assertTrue((mag1 < mag2).any())
        self.assertTrue(torch.isfinite(soft_rms(raw, torch.zeros_like(g))[1]).all())

    def test_mask(self):
        x = torch.tensor([[77.0, -11.0, 3.0, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0, 2.0, -3.0]], requires_grad=True)
        mask = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
        y = radial_direction(x, mask)
        torch.testing.assert_close(y[0, 2], torch.asinh(x[0, 2]))
        torch.testing.assert_close(y[0, 3:].norm(), torch.asinh(x[0, 3:].norm()))
        self.assertFalse(y[mask == 0].any())
        y.sum().backward()
        self.assertFalse(x.grad[mask == 0].any())
        torch.testing.assert_close(x.grad[1, :3], torch.ones(3))

    def test_units(self):
        opt, _ = bind()
        g = torch.arange(1.0, 12.0).view(1, -1)
        divisor, logs = soft_rms(opt, g)
        expected = g[:, [0, 1, 2, 7]].square().mean().sqrt()
        torch.testing.assert_close(divisor[0, 7], expected)
        torch.testing.assert_close(divisor[0, 6], g[:, 3:7].square().mean().sqrt())
        self.assertEqual(logs[0, 3, 0], 0.0)
        div, logs = soft_rms(opt, torch.zeros_like(g))
        torch.testing.assert_close(div[0, [0, 3]], torch.tensor([1.0e-3, 1.0e-4]))
        self.assertTrue(torch.isfinite(logs).all())

    def test_ring(self):
        opt, _ = bind(ring=True)
        g = torch.arange(1.0, 12.0).view(1, -1)
        div, _ = soft_rms(opt, g)
        torch.testing.assert_close(div[0, 0], g[:, :3].square().mean().sqrt())
        torch.testing.assert_close(div[0, 6], g[:, 3:7].square().mean().sqrt())
        torch.testing.assert_close(div[0, 7], g[0, 7])
        torch.testing.assert_close(div[0, 8], g[:, 8:].square().mean().sqrt())

    def test_feedback_and_transport(self):
        opt, q = bind(raw_feedback=True, joint_scale=True, history=6)
        self.assertEqual(opt.scale_groups.tolist(), [0, 0, 0, 1, 1, 1, 2, 3, 4, 4, 4])
        opt.log.copy_(torch.arange(1.0, 6.0))
        opt.history[:, :, 5, 0] = 1.0
        opt.history[:, 3:6, 5, 0] = torch.tensor([1.0, 0.0, 0.0])
        q[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        for owner in opt.embodiments:
            owner._data.joint_q = q[:, owner._qstart : owner._qstart + owner.nq]
            owner.initialize(owner._data)
        torch.testing.assert_close(opt.history[0, 3:6, 5, 0], torch.tensor([-1.0, 0.0, 0.0]))
        encode_transfer(opt, torch.ones(1, 11))
        self.assertEqual(opt.features.shape[-1], 88)
        torch.testing.assert_close(
            opt.features[0, :, 48:50], torch.tensor([[1.0, 2.0], [0.0, 3.0], [4.0, 0.0], [0.0, 5.0]])
        )
        opt.history.zero_()
        opt.active = torch.tensor([True])
        for k in range(7):
            opt.previous = torch.full((1, 11), float(k))
            opt.commit_direct(opt.previous, opt.log.clone())
        torch.testing.assert_close(opt.history[0, 0, :, 0], torch.arange(6.0, 0.0, -1.0))
