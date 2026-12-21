# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check shared weights, topology, history and packing across distinct MuJoCo trees."""

import math
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist
import warp as wp
from joint_optimizer import SharedJointOptimizer
from pilot import Trainer

from newton_neural.nedo import SolverNeDOReduced


def build(trees, checkpoint=None, **options):
    import mujoco

    bodies = []
    for tree in trees:
        bodies.extend(f'<body><joint type="{kind}"/><geom type="sphere" size="0.05"/>' for kind in tree)
        bodies.append("</body>" * len(tree))
    mj = mujoco.MjModel.from_xml_string("<mujoco><worldbody>" + "".join(bodies) + "</worldbody></mujoco>")
    net = SharedJointOptimizer(trees, checkpoint, **options)
    net.bind(SimpleNamespace(device=wp.get_device("cpu"), mj_model=mj, mjw_data=SimpleNamespace(nworld=2)))
    q = torch.tensor(mj.qpos0, dtype=torch.float32).repeat(2, 1)
    net.initialize(q)
    return net, q


class TestSharedJoint(unittest.TestCase):
    @torch.no_grad()
    def test_reject_invalid_training_step(self):
        distributed = int(os.getenv("WORLD_SIZE", "1")) > 1
        if distributed:
            dist.init_process_group("gloo")
            self.addCleanup(dist.destroy_process_group)
        net, _ = build([("hinge", "slide")])
        net.sample_budgets(43)
        net.active = torch.ones(2, dtype=torch.bool)
        net.history.fill_(1)
        trainer = Trainer(net.weights, 1)
        gradient = torch.ones(2, 2)
        cost = torch.ones(2, dtype=torch.float64)
        solver = SimpleNamespace(optimizer=net, _cost=wp.from_torch(cost), _acceleration=torch.zeros(2, 2))
        solver._objective = lambda: (gradient, cost)
        inject = not distributed or dist.get_rank() == 0
        if inject:
            gradient[1, 0] = torch.inf
        proposal, _ = trainer.propose(solver, torch.ones_like(gradient), torch.ones(1, 1))
        self.assertIsNone(proposal)
        self.assertEqual(net.frozen.tolist(), [False, inject])
        self.assertEqual(bool(net.history[1].any()), not inject)
        self.assertEqual(trainer.skipped, 1)
        self.assertEqual(len(trainer.metrics), 0)
        self.assertTrue(all(s.last_epoch == 0 for s in trainer.schedules))
        net.reset(torch.tensor([False, True]))
        self.assertFalse(net.frozen.any())
        net.active.fill_(True)
        gradient.fill_(1)
        proposal, _ = trainer.propose(solver, gradient.clone(), torch.ones(1, 1))
        self.assertIsNotNone(proposal)
        self.assertTrue(trainer.complete)
        self.assertTrue(all(s.last_epoch == 1 for s in trainer.schedules))

    def test_sender_messages(self):
        trees = [("hinge", "slide", "hinge"), ("free",)]
        opts = {"width": 32, "mlp_width": 48, "scale_by": "embodiment", "absolute_scale": True, "previous_scale": True}
        baseline, _ = build(trees, sender_decoder=False, **opts)
        sender, _ = build(trees, sender_decoder=True, **opts)
        net = sender.weights
        for key, value in baseline.weights.state_dict().items():
            self.assertTrue(torch.equal(value, net.state_dict()[key]), key)
        # Compare nonzero heads. The fresh G2 heads intentionally output zeros.
        with torch.no_grad():
            for head in (net.direction_head, net.scale_head):
                head[-1].weight.normal_(std=0.1)
            baseline.weights.scale_head.load_state_dict(net.scale_head.state_dict())
        gradient = torch.arange(1, 19, dtype=torch.float32).reshape(2, 9)
        rows = []
        hook = net.sender_decoder.register_forward_pre_hook(lambda module, args: rows.append(len(args[0])))
        direction, scale = sender(gradient)
        hook.remove()
        self.assertEqual(rows, [8])
        torch.testing.assert_close(scale, baseline(gradient)[1], rtol=0, atol=0)
        params = tuple(net.sender_decoder.parameters())
        self.assertTrue(all(g is None for g in torch.autograd.grad(scale.sum(), params, allow_unused=True)))

        # Independently transform per edge. Include self edges and a one-joint free tree.
        x = net.input_encoder(sender.features.flatten(0, 1))
        block = net.blocks[0]
        messages = block.norm1(net.sender_decoder(x[sender.source]))
        mean = torch.stack([messages[sender.target == i].mean(0) for i in range(len(x))])
        updated = x + block.projection(mean)
        expected = net.direction_head(net.output_norm(updated + block.mlp(block.norm2(updated))))
        expected = expected.view(2, -1)[:, sender.slots].tanh()
        torch.testing.assert_close(direction, expected)
        got = torch.autograd.grad(direction.sum(), params)
        ref = torch.autograd.grad(expected.sum(), params)
        for actual, wanted in zip(got, ref, strict=True):
            self.assertGreater(actual.abs().max().item(), 0)
            torch.testing.assert_close(actual, wanted, atol=2e-6, rtol=1e-5)

    def test_sender_checkpoint(self):
        trees = [("free",)]
        opts = {"width": 32, "mlp_width": 48, "scale_by": "embodiment", "absolute_scale": True, "previous_scale": True}
        net, _ = build(trees, sender_decoder=True, **opts)
        self.assertEqual(net.weights.metadata["version"], 11)
        trainer = Trainer(net.weights, 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sender.pt"
            trainer.save(path, SimpleNamespace(optimizer=net, line_search=False))
            restored, _ = build(trees, path, **opts)
            self.assertEqual(restored.weights.metadata, net.weights.metadata)
            for key, value in net.weights.state_dict().items():
                self.assertTrue(torch.equal(value, restored.weights.state_dict()[key]))
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                build(trees, path, sender_decoder=False, **opts)
        with self.assertRaisesRegex(ValueError, "direct acceleration"):
            build(trees, sender_decoder=True, acceleration_scale=False, **opts)

    def test_block_width(self):
        opts = {"scale_by": "embodiment", "absolute_scale": True, "previous_scale": True}
        trees = [("hinge", "slide"), ("free",)]
        for width, inner in ((192, None), (192, 384), (192, 192), (128, 192), (96, 192)):
            with self.subTest(width=width, inner=inner):
                net, _ = build(trees, width=width, mlp_width=inner, **opts)
                hidden = inner or 4 * width
                self.assertEqual(net.weights.metadata["layout"], (50, width, hidden, width, 6))
                self.assertEqual(net.weights.blocks[0].mlp[0].out_features, hidden)
                self.assertEqual(net.weights.blocks[0].mlp[2].in_features, hidden)
                copy = type(net.weights)(**net.weights.settings())
                copy.load_state_dict(net.weights.state_dict())
                direction, logs = net(torch.ones(2, 8))
                self.assertEqual(direction.shape, (2, 8))
                self.assertTrue(torch.isfinite(logs).all())
        with self.assertRaisesRegex(ValueError, "positive"):
            build(trees, mlp_width=0, **opts)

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

    def test_articulation_scales(self):
        trees = [("free",), ("hinge", "hinge"), ("slide",)]
        net, _ = build(trees, scale_by="embodiment")
        baseline, _ = build(trees)
        torch.testing.assert_close(net.weights.state_dict(), baseline.weights.state_dict())
        self.assertEqual(net._selection.tolist(), [0, 1, 3, 4])
        self.assertEqual(net.scale_groups.tolist(), [0, 0, 0, 1, 1, 1, 2, 2, 3])
        self.assertEqual(net.log.shape, (2, 4))
        with torch.no_grad():
            net.weights.scale_head[-1].weight.fill_(0.01)
        g = torch.randn(2, 9)
        _, logs = net(g)
        h = net.weights.trunk(net.features.flatten(0, 1), net.source, net.target, net.inv_degree).view(2, 4, -1)
        pooled = torch.stack((h[:, 0], h[:, 1:3].mean(1), h[:, 3]), 1)
        raw = net.weights.scale_head(pooled).flatten(1)[:, [0, 1, 3, 4]]
        torch.testing.assert_close(logs, net.log + raw.sign() * torch.log1p(torch.log1p(raw.abs())))
        logs.sum().backward()
        self.assertTrue(torch.isfinite(net.weights.scale_head[-1].weight.grad).all())
        g[:, 6:8].neg_()
        _, changed = net(g)
        torch.testing.assert_close(logs[:, [0, 1, 3]], changed[:, [0, 1, 3]])
        self.assertFalse(torch.equal(logs[:, 2], changed[:, 2]))

    def test_absolute_features(self):
        trees = [("hinge", "hinge"), ("slide",), ("free",)]
        for previous in (False, True):
            opts = {
                "scale_by": "embodiment",
                "absolute_scale": True,
                "previous_scale": previous,
                "log_rms": not previous,
            }
            net, _ = build(trees, **opts)
            g = torch.tensor([[3.0, 4.0, 0.0, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0]]).repeat(2, 1)
            reference = 1.0 if previous else 1e-4
            net.log.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]).log() + math.log(reference))
            _, logs = net(g)
            torch.testing.assert_close(logs, torch.full_like(logs, math.log(reference)))
            units = [1.0, 2.0, 3.0, 4.0] if previous else [math.sqrt(12.5), 0.0, 1.0, 10.0]
            a, b, c, d = torch.tensor(units).log() if previous else torch.tensor(units).log10()
            expected = 10 * torch.tanh(torch.tensor([[0, a], [0, a], [b, 0], [c, d]]) / 10)
            torch.testing.assert_close(net.features[0, :, 48:], expected)
            self.assertTrue(net.features.isfinite().all())
            self.assertEqual(net.features[0, :, 42:48].flatten().nonzero().flatten().tolist(), net.slots.tolist())
            with TemporaryDirectory() as path:
                ckpt = Path(path) / "joint.pt"
                torch.save(
                    {
                        **net.weights.metadata,
                        "network": net.weights.state_dict(),
                        "scope": "embodiment",
                        "root_weights": "shared",
                    },
                    ckpt,
                )
                other, _ = build([("slide",), ("ball",)], ckpt, **opts)
                self.assertEqual(other.log.shape, (2, 2))
                with self.assertRaises(ValueError):
                    build(trees, ckpt, scale_by="embodiment")

    @torch.no_grad()
    def test_bundled_direct_weights(self):
        weights = Path(__file__).resolve().parents[2] / "newton_neural/_src/nedo/weights"
        for name, width, hidden, version in (
            ("alphanist_g2_128x192_sender_500k.pt", 128, 192, 11),
            ("alphanist_g2_128x192_expanded_500k.pt", 128, 192, 10),
            ("alphanist_g2_128x192_500k.pt", 128, 192, 10),
            ("alphanist_g2_500k.pt", 192, 768, 10),
        ):
            with self.subTest(checkpoint=name):
                path = weights / name
                net, _ = build(
                    [("free",)],
                    path,
                    width=width,
                    mlp_width=hidden,
                    scale_by="embodiment",
                    absolute_scale=True,
                    previous_scale=True,
                )
                self.assertEqual(net.weights.metadata["version"], version)
                self.assertTrue(net.direct_log_feedback)
                self.assertTrue(net.acceleration_scale)
                self.assertEqual(net.log.count_nonzero(), 0)
                self.assertEqual(torch.load(path, map_location="cpu", weights_only=True)["updates"], 500000)

    @torch.no_grad()
    def test_acceleration_conversion(self):
        trees = [("free",), ("hinge", "slide")]
        ckpt = Path(__file__).resolve().parents[2] / "newton_neural/_src/nedo/weights/alphanist_g2_v8_500k.pt"
        opts = {"scale_by": "embodiment", "absolute_scale": True, "previous_scale": True}
        old, _ = build(trees, ckpt, **opts)
        self.assertFalse(old.acceleration_scale)
        legacy, _ = build(trees, **opts, acceleration_scale=False)
        self.assertEqual(legacy.weights.metadata, old.weights.metadata)
        torch.testing.assert_close(legacy.log, old.log)
        new, q = build(trees, ckpt, **opts, acceleration_scale=True, convert_g2=True)
        self.assertEqual(new.weights.metadata["version"], 9)
        self.assertEqual(new.weights.metadata["scale_units"], "acceleration")
        torch.testing.assert_close(new.log.exp(), torch.full_like(new.log, 4))
        gradient = torch.arange(1, 17, dtype=torch.float32).reshape(2, 8)
        for k in range(3):
            g = gradient + k
            d0, l0 = old(g)
            d1, l1 = new(g)
            torch.testing.assert_close(new.features, old.features, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(d1, d0, atol=2e-6, rtol=2e-5)
            s0 = l0.exp().index_select(1, old.scale_groups)
            s1 = l1.exp().index_select(1, new.scale_groups)
            torch.testing.assert_close(s1, s0 / 0.005**2, atol=1e-8, rtol=2e-5)
            old.commit_direct(d0, l0)
            new.commit_direct(d1, l1)
        new.log.fill_(100)
        new.initialize(q)
        torch.testing.assert_close(new.log, torch.full_like(new.log, math.log(4e8)))
        new.reset(torch.tensor([False, True]))
        torch.testing.assert_close(new.log[1].exp(), torch.full_like(new.log[1], 4))
        with self.assertRaises(ValueError):
            build(trees, ckpt, **opts, acceleration_scale=True)

    @torch.no_grad()
    def test_unclamped_g2_history(self):
        net, q = build([("free",)], scale_by="embodiment", absolute_scale=True, previous_scale=True)
        values = torch.tensor([[24.0, -24.0], [-32.0, 32.0]])
        net.log.copy_(values)
        net.initialize(q)
        torch.testing.assert_close(net.log, values)
        net.reset(torch.tensor([False, True]))
        torch.testing.assert_close(net.log[0], values[0])
        torch.testing.assert_close(net.log[1], torch.zeros(2))

    @torch.no_grad()
    def test_acceleration_step_and_training(self):
        opts = {"scale_by": "embodiment", "absolute_scale": True, "previous_scale": True}
        net, _ = build([("hinge", "slide")], **opts)
        self.assertTrue(net.acceleration_scale)
        self.assertEqual(net.weights.metadata["version"], 11)
        self.assertIsNone(net.weights.metadata["scale_carry_ratio"])
        self.assertEqual(net.log.count_nonzero(), 0)
        self.assertEqual(net.weights.scale_head[-1].bias.count_nonzero(), 0)
        self.assertEqual(net.weights.scale_head[-1].weight.count_nonzero(), 0)
        net.weights.scale_head[-1].bias.copy_(torch.tensor([math.log(2), math.log(3)]))
        self.assertEqual(net.weights.metadata["scale_units"], "acceleration")
        net.weights.direction_head[-1].bias.fill_(math.atanh(0.5))
        g = torch.ones(2, 2)
        cost = torch.ones(2, dtype=torch.float64)
        # No model timestep is available here. Both training and replay must operate in acceleration units.
        solver = object.__new__(SolverNeDOReduced)
        vars(solver).update(
            rejections=None,
            line_search=False,
            _inference=None,
            optimizer=net,
            _cost=wp.from_torch(cost),
            _acceleration=torch.zeros_like(g),
            _start=lambda optimizer: None,
            _objective=lambda: (g, cost),
            last_residual=g,
            last_cost=cost,
            neural_iterations=1,
            mjw_data=SimpleNamespace(solver_niter=torch.zeros(2, dtype=torch.int32)),
        )
        for trainer in (None, Trainer(net.weights, 1)):
            solver._acceleration.zero_()
            net.reset()
            if trainer is None:
                solver._solve()
            else:
                trainer._iterate(solver)
            # Hinge first (angular), then slide (linear).
            torch.testing.assert_close(solver._acceleration, torch.tensor([[1.5, 1.0]]).repeat(2, 1))
            torch.testing.assert_close(net.log, torch.tensor([[math.log(2), math.log(3)]]).repeat(2, 1))
            net(g)
            expected = [10 * math.tanh(math.log(v) / 10) for v in (2, 3)]
            torch.testing.assert_close(net.features[:, :, 48:], torch.tensor(expected).expand(2, 2, 2))
            torch.testing.assert_close(net.history[:, :, 0, 1], torch.full_like(g, 0.5))
        self.assertTrue(trainer.complete)
        with TemporaryDirectory() as path:
            checkpoint = Path(path) / "acceleration.pt"
            trainer.save(checkpoint, solver)
            loaded, _ = build([("hinge", "slide")], checkpoint, **opts)
            self.assertTrue(loaded.acceleration_scale)
            torch.testing.assert_close(loaded.weights.state_dict(), net.weights.state_dict())
            with self.assertRaises(ValueError):
                build([("hinge", "slide")], checkpoint, **opts, acceleration_scale=False)
            with self.assertRaises(ValueError):
                build([("hinge", "slide")], checkpoint, **opts, convert_g2=True)
