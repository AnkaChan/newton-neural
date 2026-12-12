# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The CUDA-graph replays of the training energy and of the packed network against their eager forms.

Run from ``nedo_training/rigid`` with ``python -m unittest discover -s tests``.
"""

import copy
import unittest
from dataclasses import replace

import torch
from nedo_rigid import NeDORigidTraining
from nedo_rigid.energy import body_gradient, energy
from nedo_rigid.scenes import HELD_OUT_JOINTS, TRAIN_JOINTS, Pool
from nedo_rigid.training_graph import capture_training_energy, network_proposal

from .test_optimizer import A7


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graph test")
class TrainingEnergyTest(unittest.TestCase):
    def test_partial_reset_and_changing_contacts(self):
        torch.manual_seed(311)
        net = NeDORigidTraining.from_training(A7).cuda()
        pool = Pool(net, worlds=12, pulse_worlds=2, seed=986, damping=1., drives=1.,
                    dt_range=(.001, .020), joints=TRAIN_JOINTS + HELD_OUT_JOINTS)
        sim = pool.sim
        pool.reset(range(12), (1,))
        sim.x[:2, 2] = .02
        sim.prepare()
        graph = capture_training_energy(sim)
        self.assertGreater(len(sim.context.contacts.world), 0)
        changed = torch.tensor([0, 1, 4], device=sim.x.device)
        mask = torch.isin(torch.arange(12, device=sim.x.device), changed)
        for iteration in range(3):
            if iteration:
                pool.reset([0, 1, 4], (2,))
                sim.x[:2, 2] = 2 if iteration == 1 else .01
                old = sim.context.contacts
                sim.prepare(mask)
                new = sim.context.contacts
                for field, value in vars(old).items():
                    if value is not None:
                        torch.testing.assert_close(getattr(new, field)[~mask[new.world]], value[~mask[old.world]],
                                                   rtol=0, atol=0)
            self.assertEqual(bool((sim.context.contacts.world < 2).any()), iteration != 1)
            model, context = sim.model, sim.context
            # Include a nonstationary pose as well as (possibly exact) free-motion targets.
            x, q = sim.candidate
            x = x + .001
            expected, before = body_gradient(model, x, q, context)
            actual, value = body_gradient(model, x, q, context, graph)
            torch.testing.assert_close(value, before, atol=1e-4, rtol=2e-5)
            torch.testing.assert_close(actual, expected, atol=.02, rtol=4e-4)
            # Unequal upstream world weights catch accidental summation across worlds.
            weight = torch.linspace(.1, 2, 12, device=x.device)
            gradients = []
            for fn in (energy, graph):
                pos, rot = x.detach().requires_grad_(), q.detach().requires_grad_()
                gradients.append(torch.autograd.grad(fn(model, pos, rot, context), (pos, rot), weight))
            for actual, expected in zip(gradients[1], gradients[0], strict=True):
                torch.testing.assert_close(actual, expected, atol=.02, rtol=4e-4)

        # Force growth and shrinkage, empty contacts, changed scale, and optional material fields.
        contacts = sim.context.contacts
        self.assertGreater(len(contacts.world), 0)
        for count, scale, use_world_material in ((70, .5, False), (2, .75, False), (0, 1., False), (2, .9, True)):
            indices = torch.arange(count, device=x.device) % len(contacts.world)
            rows = {name: value[indices] for name, value in vars(contacts).items() if value is not None}
            if use_world_material:
                rows.update(ke=None, kd=None, friction=None)
            context = replace(sim.context, contacts=replace(contacts, **rows), contact_scale=scale)
            expected, before = body_gradient(model, x, q, context)
            actual, value = body_gradient(model, x, q, context, graph)
            torch.testing.assert_close(value, before, atol=1e-4, rtol=2e-5)
            torch.testing.assert_close(actual, expected, atol=.02, rtol=4e-4)

    def test_packed_network_replay_tracks_weights_and_features(self):
        torch.manual_seed(138)
        net = NeDORigidTraining.from_training(A7).cuda()
        with torch.no_grad():       # the heads of new weights are zero, and a zero proposal tests nothing
            for parameter in net.network.parameters():
                if not parameter.count_nonzero():
                    parameter.normal_(std=0.05)
        reference = copy.deepcopy(net)
        pool = Pool(net, worlds=6, seed=201, joints=TRAIN_JOINTS)
        sim, model = pool.sim, pool.model
        for iteration in range(2):
            gradient = torch.randn(model.bodies, 6, device=model.world.device)
            features, _ = sim.features(gradient)
            scale = sim.history.log_scale + iteration
            eager = reference.propose(features, scale, sim.topology)
            weights = tuple(torch.randn_like(out) for out in eager)
            expected = torch.autograd.grad(eager, tuple(reference.parameters()), weights)
            outputs = network_proposal(sim, features, scale)
            actual = torch.autograd.grad(outputs, tuple(net.parameters()), weights)
            for a, b in zip(outputs, eager, strict=True):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=2e-5)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-4)
            with torch.no_grad():
                for a, b, grad in zip(net.parameters(), reference.parameters(), expected, strict=True):
                    a.add_(grad, alpha=-.001)
                    b.add_(grad, alpha=-.001)

