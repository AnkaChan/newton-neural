# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check iteration mixing, episode boundaries and history for reduced G2."""

import unittest
from types import SimpleNamespace

import torch
import warp as wp
from embodied import A8_BUDGETS
from mixed import NativeWindow, schedule
from test_joint_optimizer import build


class TestMixedTraining(unittest.TestCase):
    def test_schedule(self):
        frame, stage, budget = schedule(256, torch.Generator().manual_seed(43))
        self.assertEqual(frame.shape, (sum(A8_BUDGETS), 256))
        self.assertTrue((frame[0] == 0).all() and (stage[0] == 1).all())
        self.assertTrue((frame[-1] == len(A8_BUDGETS) - 1).all() and (stage[-1] == budget[-1]).all())
        done = stage[:-1] == budget[:-1]
        torch.testing.assert_close(frame[1:], frame[:-1] + done.long())
        torch.testing.assert_close(stage[1:], torch.where(done, 1, stage[:-1] + 1))
        draws = budget.T[stage.T == 1].reshape(256, -1)
        torch.testing.assert_close(draws.sort(dim=1).values, torch.tensor(sorted(A8_BUDGETS)).expand_as(draws))
        self.assertTrue((stage[1:].amin(1) < stage[1:].amax(1)).all())
        self.assertFalse(torch.equal(frame, schedule(256, torch.Generator().manual_seed(44))[0]))

    @torch.no_grad()
    def test_reset_and_carry(self):
        net, qpos = build([("free",)], scale_by="embodiment", absolute_scale=True, previous_scale=True)
        net.pending_resets = torch.zeros(2, dtype=torch.bool)
        net.frozen = torch.tensor([True, False])
        net.history.fill_(1)
        net.log.fill_(3)
        empty = wp.zeros(0, device="cpu")
        fields = dict.fromkeys("ne nf nefc M qacc_smooth qfrc_smooth qfrc_constraint".split(), empty)
        rows = dict.fromkeys("type id D aref frictionloss J J_rowadr J_rownnz J_colind Ma state force".split(), empty)
        warm = torch.arange(12, dtype=torch.float32).reshape(2, 6)
        data = SimpleNamespace(
            nworld=2,
            qpos=wp.from_torch(qpos),
            qacc_warmstart=wp.from_torch(warm),
            qacc=wp.zeros((2, 6), device="cpu"),
            efc=SimpleNamespace(**rows),
            **fields,
        )
        window = NativeWindow(SimpleNamespace(optimizer=net, mjw_data=data))
        shadow = window.shadow

        def start(optimizer):
            shadow._acceleration.copy_(wp.to_torch(shadow.mjw_data.qacc_warmstart))
            optimizer.initialize(wp.to_torch(shadow.mjw_data.qpos))

        shadow._start = start
        shadow._objective = lambda: None
        window.capture(0)
        net.reset(torch.tensor([True, False, True]))
        # Rotate only the second world's next physical frame by 180 degrees about x.
        qpos[1, 3:] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        warm.add_(20)
        window.capture(1)
        self.assertTrue(net.frozen[0] and (net.history == 1).all())
        window.load(torch.tensor([0, 0]), torch.tensor([True, True]))
        torch.testing.assert_close(shadow._acceleration, warm - 20)
        self.assertTrue(net.frozen[0])
        shadow._acceleration.fill_(42)
        net.history[1].fill_(4)
        window.load(torch.tensor([1, 0]), torch.tensor([True, False]))
        self.assertTrue(net.active.all() and not net.pending_resets.any())
        self.assertTrue((net.history[0] == 0).all() and (net.history[1] == 4).all())
        self.assertTrue((net.log[0] == 0).all() and (net.log[1] == 3).all())
        torch.testing.assert_close(shadow._acceleration[0], warm[0])
        self.assertTrue((shadow._acceleration[1] == 42).all())
        window.load(torch.tensor([1, 1]), torch.tensor([False, True]))
        self.assertTrue((net.history[1, :4] == 4).all() and (net.history[1, 4:] == -4).all())
        torch.testing.assert_close(shadow._acceleration, warm)
        self.assertFalse(wp.to_torch(data.qacc).any())
