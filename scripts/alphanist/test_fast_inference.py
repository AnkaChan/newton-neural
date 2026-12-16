# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare the fused deployment kernels with the training equations on a partial batch tile."""

import importlib.util
import unittest
from types import SimpleNamespace

import torch
import warp as wp
from embodied import EmbodiedOptimizer

HAS_TRITON = torch.cuda.is_available() and torch.version.cuda and importlib.util.find_spec("triton")
if HAS_TRITON:
    from fast_inference import FrozenStep


@unittest.skipUnless(HAS_TRITON, "Needs NVIDIA CUDA and Triton")
class TestFrozenStep(unittest.TestCase):
    @torch.no_grad()
    def test_owner_updates(self):
        for history, log_rms, absolute_scale, previous_scale in (
            ("clear", False, False, False),
            ("carry", False, False, False),
            ("carry", True, False, False),
            ("carry", False, True, False),
            ("carry", False, False, True),
            ("carry", False, True, True),
            ("carry", True, True, False),
        ):
            with self.subTest(history=history, rms=log_rms, absolute=absolute_scale, previous=previous_scale):
                self.compare_owner_updates(history, log_rms, absolute_scale, previous_scale)

    def compare_owner_updates(self, history, log_rms, absolute_scale, previous_scale):
        wp.init()
        batch = 257
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.manual_seed(42)
            net = EmbodiedOptimizer(
                "plain", history=history, log_rms=log_rms, absolute_scale=absolute_scale, previous_scale=previous_scale
            ).cuda()
            net.weights.decoder.weight.normal_(std=0.04)
            net.weights.decoder.bias.uniform_(-0.2, 0.2)
            if absolute_scale:
                net.weights.decoder.bias[:, :, 9:11].uniform_(-11, -8)
            net.sections = [slice(0, 6), slice(6, 12), slice(12, 21), slice(21, 27), slice(27, 33)]
            net.groups = net.scale_groups.expand(batch, -1)
            net.counts = net.scale_groups.bincount(minlength=10).float()
            net.features = torch.zeros(5, batch, net.weights.metadata["layout"][0], device="cuda")
            acc = torch.randn(batch, 33, device="cuda")
            dt = torch.linspace(0.004, 0.006, batch, device="cuda")
            ma, smooth, constraint = torch.randn(3, batch, 33, device="cuda").unbind()
            ma[0] = smooth[0] = constraint[0] = 0
            ma[1, 12:19] *= 1e22
            solver = SimpleNamespace(
                _acceleration=acc,
                mjw_model=SimpleNamespace(opt=SimpleNamespace(timestep=wp.from_torch(dt))),
                mjw_data=SimpleNamespace(
                    efc=SimpleNamespace(Ma=wp.from_torch(ma)),
                    qfrc_smooth=wp.from_torch(smooth),
                    qfrc_constraint=wp.from_torch(constraint),
                ),
            )
            gradient = ma - smooth - constraint
            for precision, tolerance in (("fp32", 1e-5), ("fp16", 0.004)):
                with self.subTest(precision=precision):
                    net.history = torch.randn(batch, 33, 3, 2, device="cuda")
                    net.log = torch.full((batch, 10), -9.0, device="cuda")
                    if previous_scale:
                        net.log.uniform_(-12, -7)
                        net.weights.encoder.weight[:, :, 66:68].uniform_(-0.2, 0.2)
                    step = FrozenStep(solver, net, precision)
                    for _ in range(3):
                        direction, logs = net(gradient)
                        features = net.features.clone()
                        scale = logs.exp().index_select(1, net.scale_groups)
                        target = acc + direction * scale / dt[:, None].square()
                        previous = net.history.clone()
                        before = acc.clone()
                        step.features.fill_(float("nan"))
                        step.pack()
                        step.network()
                        step.apply()
                        torch.testing.assert_close(step.features.float(), features, rtol=tolerance, atol=tolerance)
                        torch.testing.assert_close(net.log, logs, rtol=0, atol=tolerance)
                        torch.testing.assert_close(acc, target, rtol=tolerance, atol=tolerance * 10)
                        torch.testing.assert_close(net.history[:, :, 1:], previous[:, :, :-1], rtol=0, atol=0)
                        torch.testing.assert_close(net.history[:, :, 0, 0], gradient, rtol=0, atol=0)
                        realized = (
                            (acc - before) * dt[:, None].square() / net.log.exp().index_select(1, net.scale_groups)
                        )
                        torch.testing.assert_close(net.history[:, :, 0, 1], realized, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
