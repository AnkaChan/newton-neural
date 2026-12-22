# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test graph connectivity, coarse paths, compatible checkpoints and matched training schedules."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import warp as wp
from articulation_graph import ArticulationGraph, hierarchy, mean
from asset_replay import AssetPool
from joint_optimizer import SharedJointOptimizer


class TestArticulationGraph(unittest.TestCase):
    def test_information_flow(self):
        edges = torch.zeros(2, 9, 9)
        for i in range(6):
            edges[0, i, i + 1] = edges[0, i + 1, i] = 1 + i
        edges[0, 7, 8] = edges[0, 8, 7] = 1
        edges[1, 0, 1] = edges[1, 1, 0] = 1
        for mode in ("local", "component", "unet"):
            with self.subTest(mode=mode):
                torch.manual_seed(10)
                block = ArticulationGraph(mode, 16)
                x = torch.randn(2, 9, 32, requires_grad=True)
                graph = (mean(edges), *hierarchy(edges, mode))
                direction, scale = block(x, graph)
                self.assertEqual(int(direction[1, 2:].count_nonzero()), 0)
                for out in (direction, scale):
                    grad = torch.autograd.grad(out[0, 0].sum(), x, retain_graph=True)[0]
                    self.assertGreater(float(grad[0, 1].norm()), 0)
                    self.assertEqual(bool(grad[0, 6].any()), mode != "local")
                    self.assertFalse(grad[1].any() or grad[0, 7:].any())
                (direction.sum() + scale.sum()).backward()
                for param in block.parameters():
                    self.assertTrue(param.grad is not None and torch.isfinite(param.grad).all())
                if mode == "unet":
                    for reduce, expand, _ in graph[-1]:
                        self.assertTrue((expand.sum(-1) == 1).all())
                        self.assertTrue((expand.sum(1) <= 2).all())
                        self.assertTrue((reduce.sum(-1) <= 1).all())

    def test_common_weights_and_reload(self):
        def new(mode=None, path=None):
            return SharedJointOptimizer(
                [("free",)],
                path,
                width=128,
                mlp_width=192,
                absolute_scale=True,
                previous_scale=True,
                scale_by="embodiment",
                sender_decoder=True,
                hierarchy=mode,
            ).weights

        base = new("none")
        with TemporaryDirectory() as root:
            for mode in ("none", "local", "component", "unet"):
                net = new(mode)
                for k, v in base.state_dict().items():
                    self.assertTrue(torch.equal(v, net.state_dict()[k]))
                ckpt = Path(root) / "test.pt"
                torch.save(
                    dict(**net.metadata, root_weights="shared", scope="embodiment", network=net.state_dict()), ckpt
                )
                copy = new(path=ckpt)
                self.assertEqual(copy.metadata, net.metadata)
                if mode != "none":
                    with self.assertRaises(ValueError):
                        new("none", ckpt)

    def test_sampler(self):
        with TemporaryDirectory() as root:
            grids = ["grid_2", "grid_4", "grid_8"]
            other = [f"arm{i}" for i in range(20)]
            keys = [f"asset{i}" for i in range(67)] + other + grids + ["hammer"]
            manifest = {
                "files": dict.fromkeys(keys),
                "length": 12,
                "interaction_layouts": grids + other,
                "grid_layouts": grids,
            }
            p = Path(root)
            (p / "manifest.json").write_text(json.dumps(manifest))
            for rank in range(8):
                pool = AssetPool(p, 128, None, 43, wp.get_device("cpu"), rank, 8, interaction_mix=True)
                observed = []
                for tick in range(1000):
                    if pool.select_scene(tick, ["live"]) is pool:
                        observed.append(pool.name)
                self.assertEqual(set(observed), set(keys))
                self.assertEqual(sum(name in grids for name in observed), 200)
                self.assertEqual(sum(name in other for name in observed), 400)
