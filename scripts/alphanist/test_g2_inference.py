# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check frozen G2 inference against the bundled checkpoint and the reference joint optimizer."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import warp as wp
from joint_optimizer import SharedJointOptimizer

HAS_TRITON = torch.cuda.is_available() and torch.version.cuda and importlib.util.find_spec("triton")
if HAS_TRITON:
    from g2_inference import FrozenG2, _sparse_forces


def build(batch, precision, layout=None, *, sender=True):
    import mujoco

    trees = [("free",), ("free",), ("hinge",) * 7 + ("slide",) * 2, ("free",), ("free",)]
    free = '<body><freejoint/><geom type="sphere" size=".05"/></body>'
    link = '<body><joint type="hinge"/><geom type="sphere" size=".05"/>'
    finger = '<body><joint type="slide"/><geom type="sphere" size=".05"/></body>'
    bodies = free * 2 + link * 7 + finger * 2 + "</body>" * 7 + free * 2
    mj = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{bodies}</worldbody></mujoco>")
    variant = "sender" if sender else "expanded"
    checkpoint = (
        Path(__file__).resolve().parents[2] / f"newton_neural/_src/nedo/weights/alphanist_g2_128x192_{variant}_500k.pt"
    )
    width, hidden = layout or (128, 192)
    net = SharedJointOptimizer(
        trees,
        checkpoint if layout is None else None,
        width=width,
        mlp_width=hidden,
        scale_by="embodiment",
        absolute_scale=True,
        previous_scale=True,
    )
    if layout is not None:
        # Exercise both heads. Fresh training models initialize their last layers to zero.
        for head in (net.weights.direction_head, net.weights.scale_head):
            head[-1].weight.normal_(std=0.03)
    ma, smooth, constraint = torch.randn(3, batch, 33, device="cuda").unbind()
    ma[0] = smooth[0] = constraint[0] = 0
    ma[1, 12:19] *= 1e22
    solver = SimpleNamespace(
        device=wp.get_device("cuda:0"),
        mj_model=mj,
        _acceleration=torch.randn_like(ma),
        mjw_data=SimpleNamespace(
            nworld=batch,
            efc=SimpleNamespace(Ma=wp.from_torch(ma)),
            qfrc_smooth=wp.from_torch(smooth),
            qfrc_constraint=wp.from_torch(constraint),
        ),
    )
    net.bind(solver)
    net.log.normal_()
    net.history.normal_()
    return FrozenG2(solver, net, precision)


@unittest.skipUnless(HAS_TRITON, "Needs NVIDIA CUDA and Triton")
class TestFrozenG2(unittest.TestCase):
    def test_sparse_forces(self):
        # A partial world, an empty world and more rows than lanes. Two
        # columns per row exercise coupled forces and a symmetric mass matrix.
        wp.init()
        rows = 135
        device = "cuda:0"
        with torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(42)
            acc = torch.randn(3, 33, device=device)
            col = torch.arange(rows, device=device) % 33
            cols = torch.stack((col, (col + 1) % 33), 1).expand(3, -1, -1)
            jac = torch.randn(3, rows, 2, device=device)
            diag = torch.rand(3, rows, device=device)
            ref = torch.randn_like(diag)
            limit = torch.rand_like(diag)
            nefc = torch.tensor([rows, 17, 0], device=device)
            mass = torch.rand_like(acc)
            index = torch.arange(33, device=device)
            # M is diagonal, with entries stored in reverse order.
            ma = torch.empty_like(acc)
            reaction = torch.zeros_like(acc)
            inputs = [
                torch.full_like(nefc, 5),
                torch.full_like(nefc, 4),
                nefc,
                torch.full_like(diag, 2, dtype=torch.int32),
                (2 * torch.arange(rows, device=device)).expand(3, -1),
                cols.reshape(3, 1, -1),
                jac.reshape(3, 1, -1),
                diag,
                ref,
                limit,
                torch.arange(34, device=device),
                index,
                32 - index,
                mass,
                acc,
                ma,
                reaction,
            ]
            tensors = [t.int().contiguous() if t.dtype == torch.long else t for t in inputs]
            wp.launch(
                _sparse_forces,
                dim=(3, 128),
                block_dim=128,
                inputs=[wp.from_torch(t) for t in tensors],
                device=device,
                stream=wp.stream_from_torch(torch.cuda.current_stream()),
            )
            dense = acc.new_zeros(3, rows, 33).scatter_(2, cols, jac)
            force = diag * (ref - (dense * acc[:, None]).sum(2))
            force[:, 5:9] = force[:, 5:9].clamp(-limit[:, 5:9], limit[:, 5:9])
            force[:, 9:].clamp_min_(0)
            force.masked_fill_(torch.arange(rows, device=device) >= nefc[:, None], 0)
            torch.testing.assert_close(ma, acc * mass.flip(1))
            torch.testing.assert_close(reaction, (dense * force[:, :, None]).sum(1))

    @torch.no_grad()
    def test_history_transport(self):
        wp.init()
        step = build(17, "fp16")
        for _ in range(3):
            qpos = torch.randn(17, 37, device="cuda")
            for offset in (3, 10, 26, 33):
                frame = qpos[:, offset : offset + 4]
                frame.div_(frame.norm(dim=1, keepdim=True))
            before = step.net.history.clone()
            step.net.initialize(qpos)
            expected = step.net.history.clone()
            step.net.history.copy_(before)
            step.initialize(qpos)
            torch.testing.assert_close(step.net.history, expected)
            step.net.reset(torch.arange(17, device="cuda") % 2 == 0)

    @torch.no_grad()
    def test_widths(self):
        wp.init()
        with torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(42)
            for layout in ((192, 768), (192, 384), (192, 192), (128, 192), (96, 192)):
                for precision, tolerance in (("fp32", 1e-4), ("fp16", 0.003)):
                    with self.subTest(layout=layout, precision=precision):
                        step = build(17, precision, layout)
                        ma, smooth, constraint = step.forces
                        direction, logs = step.net(ma - smooth - constraint)
                        step.pack()
                        step.network()
                        predicted = step.direction.view(17, 78).index_select(1, step.net.slots).tanh()
                        torch.testing.assert_close(predicted, direction, rtol=0, atol=tolerance)
                        torch.testing.assert_close(step.net.log, logs, rtol=0, atol=tolerance)
            with self.assertRaisesRegex(ValueError, "divisible"):
                build(17, "fp16", (96, 190))

    @torch.no_grad()
    def test_inference(self):
        wp.init()
        with torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(42)
            for sender in (True, False):
                for precision, tolerance in (("fp32", 1e-4), ("fp16", 0.03)):
                    with self.subTest(sender=sender, precision=precision):
                        step = build(257, precision, sender=sender)
                        net = step.net
                        ma, smooth, constraint = step.forces
                        for _ in range(3):
                            gradient = ma - smooth - constraint
                            direction, logs = net(gradient)
                            before = step.acc.clone()
                            previous = net.history.clone()
                            step.pack()
                            step.network()
                            step.apply()
                            packed = step.features.view(257, 13, 64)
                            torch.testing.assert_close(
                                packed[:, :, :50].float(), net.features, rtol=tolerance, atol=tolerance
                            )
                            self.assertEqual(packed[:, :, 50:].count_nonzero(), 0)
                            predicted = step.direction.view(257, 78).index_select(1, net.slots).tanh()
                            torch.testing.assert_close(predicted, direction, rtol=0, atol=tolerance)
                            torch.testing.assert_close(net.log, logs, rtol=0, atol=tolerance)
                            scale = net.log.exp().index_select(1, net.scale_groups)
                            torch.testing.assert_close(step.acc, before + predicted * scale)
                            torch.testing.assert_close(net.history[:, :, 1:], previous[:, :, :-1], rtol=0, atol=0)
                            torch.testing.assert_close(net.history[:, :, 0, 0], gradient, rtol=0, atol=0)
                            torch.testing.assert_close(net.history[:, :, 0, 1], (step.acc - before) / scale)
                            ma.normal_()


if __name__ == "__main__":
    unittest.main()
