# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test shared gradient weighting and native contacts in the supplemental G2 scenes."""

import os
import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist
import warp as wp
from pilot import Trainer
from synthetic import SyntheticScene, impact, pusher
from test_joint_optimizer import build

from newton_neural.nedo import SolverNeDOReduced


def problem(trees):
    net, _ = build(trees, width=32, mlp_width=48, scale_by="embodiment", absolute_scale=True, previous_scale=True)
    net.active = torch.ones(2, dtype=torch.bool)
    net.frozen = ~net.active
    cost = torch.zeros(2, dtype=torch.float64)
    gradient = torch.ones(net.history.shape[:2])
    solver = SimpleNamespace(
        optimizer=net,
        _cost=wp.from_torch(cost),
        _acceleration=torch.zeros_like(gradient),
        last_residual=gradient,
        last_cost=cost,
        line_search=False,
    )
    solver._objective = lambda: (gradient, cost)
    solver._commit_direct = SolverNeDOReduced._commit_direct.__get__(solver)
    return solver


class TestSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workers = int(os.getenv("WORLD_SIZE", "1"))
        cls.rank = 0
        if cls.workers > 1:
            # Other torchrun tests can create and destroy a group on the same rendezvous store.
            store, cls.rank, _ = next(dist.rendezvous("env://"))
            dist.init_process_group(
                "gloo", store=dist.PrefixStore("synthetic", store), rank=cls.rank, world_size=cls.workers
            )
            cls.addClassCleanup(dist.destroy_process_group)

    @torch.no_grad()
    def test_world_weighted_gradients(self):
        main = problem([("hinge", "slide")])
        other = problem([("free",)])
        network = main.optimizer.weights
        other.optimizer.weights = network
        other.optimizer.active[1] = self.rank != 0
        other.last_residual.neg_()
        trainer = Trainer(network, 1)

        def grads():
            return torch.nn.utils.parameters_to_vector([p.grad for p in network.parameters()])

        separate = []
        for solver in (main, other):
            network.zero_grad()
            trainer._backward_proposal(solver, solver.last_residual.clone(), None, solver.optimizer.active.sum())
            separate.append(grads())
        self.assertGreater((separate[0] - separate[1]).norm().item(), 0)
        trainer.train_iteration(main, None, other)
        # Only rank zero masks a synthetic world. Both sources have identical examples within each layout.
        primary_count = 2 * self.workers
        synthetic_count = primary_count - 1
        expected = (primary_count * separate[0] + synthetic_count * separate[1]) / (primary_count + synthetic_count)
        torch.testing.assert_close(grads(), expected)
        self.assertTrue(trainer.complete)
        self.assertTrue(all(schedule.last_epoch == 1 for schedule in trainer.schedules))
        self.assertTrue(other.optimizer.history[0].any())
        self.assertEqual(bool(other.optimizer.history[1].any()), self.rank != 0)

    @torch.no_grad()
    def test_invalid_synthetic_world(self):
        main = problem([("hinge",)])
        other = problem([("free",)])
        other.optimizer.weights = main.optimizer.weights
        if self.rank == 0:
            other.last_residual[1, 0] = torch.inf
        trainer = Trainer(main.optimizer.weights, 1)
        trainer.train_iteration(main, None, other)
        self.assertFalse(main.optimizer.frozen.any())
        self.assertEqual(other.optimizer.frozen.tolist(), [False, self.rank == 0])
        self.assertEqual(trainer.skipped, 1)
        self.assertFalse(trainer.complete)
        self.assertTrue(all(schedule.last_epoch == 0 for schedule in trainer.schedules))

    @unittest.skipUnless(torch.cuda.is_available(), "Native MJWarp scenes require CUDA")
    @torch.no_grad()
    def test_native_scenes(self):
        device = wp.get_device("cuda:0")
        with wp.ScopedDevice(device), torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))):
            network = problem([("free",)]).optimizer.weights.cuda()
            for build_scene, dofs, split in ((pusher, 8, 2), (impact, 22, 3)):
                worlds = 64
                scene = SyntheticScene(build_scene, worlds, network, 400043, device)
                self.assertIs(scene.solver.optimizer.weights, network)
                self.assertEqual(scene.solver.mj_model.nv, dofs)
                hits = []
                for _ in range(8):
                    scene.collect(0.005)
                    if build_scene is impact:
                        # Undamped impacts at this seed accelerated the light links beyond 100 rad/s.
                        speeds = wp.to_torch(scene.state.joint_qd).view(worlds, -1)[:, 6:10]
                        self.assertLess(float(speeds.abs().max()), 100)
                    contacts = scene.contacts
                    count = int(wp.to_torch(contacts.rigid_contact_count)[0])
                    shape = torch.stack(
                        [wp.to_torch(s)[:count] for s in (contacts.rigid_contact_shape0, contacts.rigid_contact_shape1)]
                    )
                    bodies = wp.to_torch(scene.model.shape_body)[shape.long()]
                    local = bodies % (scene.model.body_count // scene.worlds)
                    hits.append(((bodies >= 0).all(0) & (local < split).any(0) & (local >= split).any(0)).any())
                self.assertTrue(torch.stack(hits).any(), scene.name)
                scene.collect(0.005)
                self.assertTrue(scene.window.resets[0].all())
                self.assertFalse(scene.window.resets[1:].any())
                scene.window.load(torch.zeros(worlds, device="cuda", dtype=torch.long), scene.window.resets[0])
                self.assertTrue(scene.window.shadow.last_residual.isfinite().all())
