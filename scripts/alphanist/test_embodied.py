# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the two fixed-layout arms and compare batched training to independent PyTorch calculations."""

import math
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from embodied import EmbodiedOptimizer, inertia_features
from owner_training import OwnerMuon, average_gradients


class TestEmbodied(unittest.TestCase):
    def test_inertia(self):
        # Rotate the mass axes by +45 degrees around z. The xy product must be negative.
        half = math.pi / 8
        actual = inertia_features(
            torch.tensor([0.2]),
            torch.tensor([[0.01, -0.01, 0.0]]),
            torch.tensor([[1.0, 3.0, 4.0]]) * 1e-5,
            torch.tensor([[math.cos(half), 0.0, 0.0, math.sin(half)]]),
        )
        torch.testing.assert_close(actual.sinh(), torch.tensor([[2.0, 1.0, -1.0, 0.0, 2.0, 2.0, 4.0, -1.0, 0.0, 0.0]]))

    def test_latent_size(self):
        for width in (64, 96, 128):
            with self.subTest(width=width), TemporaryDirectory() as root:
                optimizer = EmbodiedOptimizer("plain", latent_size=width)
                weights = optimizer.weights
                self.assertEqual(weights.metadata["layout"], (64, width, 256, width, 16))
                self.assertTrue(all(e.width == width for e in optimizer.embodiments))
                self.assertEqual(weights.up.weight.shape, (5, 256, width))
                self.assertEqual(weights.down.weight.shape, (5, width, 256))
                self.assertEqual(weights(torch.randn(5, 7, 64)).shape, (5, 7, 16))
                if width == 96:
                    torch.testing.assert_close(weights.state_dict(), EmbodiedOptimizer("plain").weights.state_dict())
                path = Path(root) / "checkpoint.pt"
                torch.save({**weights.metadata, "network": weights.state_dict()}, path)
                loaded = EmbodiedOptimizer("plain", path, latent_size=width)
                torch.testing.assert_close(loaded.weights.state_dict(), weights.state_dict())
                with self.assertRaisesRegex(ValueError, "layout"):
                    EmbodiedOptimizer("plain", path, latent_size=width + 1)

    def test_owner_isolation(self):
        w = EmbodiedOptimizer("plain").weights
        other = EmbodiedOptimizer("inertia").weights
        torch.testing.assert_close(w.state_dict(), other.state_dict(), rtol=0, atol=0)
        torch.nn.init.normal_(w.decoder.weight)
        x = torch.randn(5, 16, 64)
        y = w(x)
        x[3].add_(2)
        diff = (w(x) - y).abs().sum(dim=(1, 2))
        self.assertEqual(diff.nonzero().flatten().tolist(), [3])
        self.assertEqual(y.shape, (5, 16, 16))

    def test_muon(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for rows, cols in ((96, 64), (256, 96), (96, 256)):
            p = torch.nn.Parameter(torch.randn(5, rows, cols, device=device))
            ref = [torch.nn.Parameter(row.clone()) for row in p.detach()]
            batched = OwnerMuon([p], lr=3.5e-5)
            separate = torch.optim.Muon(ref, lr=3.5e-5, adjust_lr_fn="match_rms_adamw")
            for _ in range(3):
                p.grad = torch.randn_like(p)
                for leaf, g in zip(ref, p.grad, strict=True):
                    leaf.grad = g.contiguous()
                batched.step()
                separate.step()
                torch.testing.assert_close(p, torch.stack(ref), atol=2e-6, rtol=1e-6)

    @unittest.skipUnless(int(os.getenv("WORLD_SIZE", "1")) > 1, "Run with torchrun for NCCL equivalence")
    def test_global_gradient(self):
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        try:
            n = dist.get_world_size()
            torch.manual_seed(394327)
            for width in (64, 96, 128):
                net = EmbodiedOptimizer("inertia", latent_size=width).weights.cuda()
                torch.nn.init.normal_(net.decoder.weight, std=0.1)
                x = torch.randn(5, n * 256, 64, device="cuda")
                net(x).square().mean().backward()
                ref = torch.nn.utils.parameters_to_vector([p.grad for p in net.parameters()])
                net.zero_grad(set_to_none=True)
                net(x.chunk(n, dim=1)[dist.get_rank()]).square().mean().backward()
                average_gradients(net)
                result = torch.nn.utils.parameters_to_vector([p.grad for p in net.parameters()])
                torch.testing.assert_close(ref, result, atol=1e-7, rtol=1e-5)
                print(width, "Global gradient max absolute error", (ref - result).abs().max().item())
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
