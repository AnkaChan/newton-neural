# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test the asset schedule and the packing of variable-length native constraints."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import warp as wp
from asset_replay import AssetPool, RecordedWindow
from mixed import NativeWindow


class TestAssetReplay(unittest.TestCase):
    def test_schedule(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            names = [str(i) for i in range(67)]
            manifest = {"length": 12, "timestep": 0.005, "files": dict.fromkeys([*names, "hammer"], "bad")}
            (directory / "manifest.json").write_text(json.dumps(manifest))
            pools = [AssetPool(directory, 128, None, i, wp.get_device("cpu"), i, 8) for i in range(8)]
            for t in range(0, 136, 4):
                self.assertEqual({p.select(t + 1).name for p in pools}, {"hammer"})
                self.assertEqual(len({p.select(t + 2).name for p in pools}), 8)
            for p in pools:
                self.assertEqual({p.select(i).name for i in range(136) if i % 4 >= 2}, set(names))
            (directory / "hammer.npz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Unexpected training data"):
                pools[0].select(1).collect(0.005)

    def test_interaction_mix(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            newton = {f"base{i}" for i in range(67)}
            coupled = {f"pair{i}" for i in range(20)}
            manifest = {
                "length": 12,
                "files": dict.fromkeys(sorted(newton | coupled | {"hammer"})),
                "interaction_layouts": sorted(coupled),
            }
            (directory / "manifest.json").write_text(json.dumps(manifest))
            pools = [
                AssetPool(directory, 128, None, i, wp.get_device("cpu"), i, 8, interaction_mix=True) for i in range(8)
            ]
            visits = [[] for _ in pools]
            for t in range(680):
                names = []
                for pool, log in zip(pools, visits, strict=True):
                    scene = pool.select_scene(t, ["pusher", "impact"])
                    names.append(pool.name if scene is pool else scene)
                    log.append(names[-1])
                if t % 10 == 0:
                    self.assertEqual(len(set(names)), 1)
                else:
                    self.assertFalse({"impact", "pusher"}.intersection(names))
                    self.assertEqual(len(names), len(set(names)))
            for log in visits:
                self.assertEqual(set(log), newton | coupled | {"hammer", "pusher", "impact"})
                self.assertEqual(sum(name in coupled for name in log), 408)
                self.assertEqual(sum(name in newton for name in log), 136)
                self.assertEqual(log.count("hammer"), 68)
                self.assertEqual(log.count("pusher"), 34)
                self.assertEqual(log.count("impact"), 34)

    def test_manipulation(self):
        names = ["assets", "solo", "team", "shared", "transfer", "mechanisms", "contact", "hammer"]
        groups = {name: [[name]] for name in names}
        groups["assets"] = [["robot1", "robot2", "robot3"], ["example"]]
        layouts = [k for families in groups.values() for family in families for k in family]
        manifest = {"length": 12, "files": dict.fromkeys(layouts, "bad"), "manipulation_groups": groups}
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            path = directory / "manifest.json"
            path.write_text(json.dumps(manifest))
            for rank in range(8):
                pool = AssetPool(directory, 128, None, 1, wp.get_device("cpu"), rank, 8, manipulation_mix=True)
                log = [pool.select_scene(t, ()).name for t in range(16 * 3)]
                self.assertEqual(set(log), set(layouts))
                for name, count in zip(names[1:], [4, 2, 2, 1, 1, 1, 1], strict=True):
                    self.assertEqual(log.count(name), count * 3)
                self.assertEqual(log.count("example"), 6)
                for k in ("robot1", "robot2", "robot3"):
                    self.assertEqual(log.count(k), 2)
            groups["team"].append(["grid_2"])
            manifest["files"]["grid_2"] = "bad"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "linked grids"):
                AssetPool(directory, 128, None, 1, wp.get_device("cpu"), 0, 8, manipulation_mix=True)

    def test_rows(self):
        wp.init()
        counts = np.tile(np.array([2, 0, 1], np.int32), 8)
        arrays = {"nefc": counts, "ne": counts * 0, "nf": counts * 0}
        for key in ("M", "qpos", "qacc_warmstart", "qacc_smooth", "qfrc_smooth"):
            arrays[key] = np.zeros((24, 1), np.float32)
        d = SimpleNamespace(nworld=2, efc=SimpleNamespace())
        for key, value in arrays.items():
            setattr(d, key, wp.from_torch(torch.zeros_like(torch.from_numpy(value[:2]))))
        for key in ("type", "D", "aref", "frictionloss", "J"):
            arrays[key] = np.arange(24, dtype=np.float32)
            if key == "J":
                arrays[key] = arrays[key][:, None]
            setattr(d.efc, key, wp.zeros((2, 2, 1) if key == "J" else (2, 2), device="cpu"))
        problem = SimpleNamespace(
            mjw_data=d, mjw_model=SimpleNamespace(is_sparse=False), _acceleration=torch.empty(2, 1)
        )
        window = RecordedWindow(problem, arrays, np.array([1, 0]))
        with patch.object(NativeWindow, "load"):
            window.load(torch.tensor([0, 2]), torch.ones(2, dtype=torch.bool))
        torch.testing.assert_close(wp.to_torch(d.efc.J)[:, :, 0], torch.tensor([[12.0, 13.0], [2.0, 0.0]]))
        self.assertTrue(window.resets[0].all() and not window.resets[1:].any())
