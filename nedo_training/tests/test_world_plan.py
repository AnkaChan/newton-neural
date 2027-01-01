# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check placement independently of CUDA, the training bank and the machine's GPU count."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nedo_placement import GPU, Group, load_plan, plan
from nedo_placement.adapters import maximal_shard, reduced_layout
from nedo_placement.monitor import Monitor

EXAMPLES = Path(__file__).resolve().parents[1] / "nedo_placement/examples"


def baseline():
    return SimpleNamespace(
        assets="bank",
        asset_names=["big", "small"],
        asset_exclude=[],
        asset_worlds=2,
        worlds=6,
        pulse_worlds=1,
        impact_worlds=1,
        shape_worlds=1,
        link_variant_worlds=2,
        rigid_baseline=True,
    )


class TestPlacement(unittest.TestCase):
    def test_examples(self):
        for name, size, local in [
            ("maximal", 4, {"recipe": 4}),
            ("maximal-diverse", 4, {"recipe": 2}),
            ("deformable", 2, {"slots": 2, "samples": 1}),
            ("reduced", 2, {"policy": 4, "synthetic": 4}),
        ]:
            ranks = load_plan(EXAMPLES / f"{name}.json", size)
            self.assertEqual([r.items for r in ranks], [local] * size)
        with self.assertRaises(ValueError):
            load_plan(EXAMPLES / "maximal.json", 2)

    def test_speed_and_memory(self):
        work = [Group({"world": 1}, 6, 8, 2)]
        ranks = plan([GPU(100, 4, 2), GPU(100, 4)], work)
        self.assertEqual([r.items["world"] for r in ranks], [4, 2])
        self.assertEqual([r.compute_ms for r in ranks], [4, 4])
        ranks = plan([GPU(20, 4, 2), GPU(100, 4)], work)
        self.assertEqual([r.estimated_mib for r in ranks], [20, 36])
        with self.assertRaisesRegex(ValueError, "memory budgets"):
            plan([GPU(20, 4), GPU(35, 4)], work)

    def test_memory_first_retry(self):
        groups = [Group({"light": 1}, 2, 2, 6), Group({"heavy": 1}, 1, 10, 4)]
        ranks = plan([GPU(10, 0), GPU(4, 0)], groups)
        self.assertEqual([r.items for r in ranks], [{"heavy": 1}, {"light": 2}])

    def test_spread_heavy_assets(self):
        groups = [Group({"chains": 1}, 4, 5, 6), Group({"big": 1}, 4, 60, 50), Group({"small": 1}, 4, 3, 1)]
        placement = plan([GPU(100, 8)] * 4, groups)
        for rank in range(4):
            args = baseline()
            total, copies = maximal_shard(args, placement, rank)
            self.assertEqual((total, copies), (32, {"big": 1, "small": 1}))
        placement[0].items.pop("big")
        with self.assertRaisesRegex(ValueError, "copies of big"):
            maximal_shard(baseline(), placement, 1)

    def test_uneven_world_count(self):
        ranks = plan([GPU(100, 5)] * 2, [Group({"recipe": 1}, 3, 10, 2)])
        args = baseline()
        total, copies = maximal_shard(args, ranks, 0)
        self.assertEqual(
            (total, copies, args.worlds, args.asset_worlds, args.link_variant_worlds),
            (24, {"big": 2, "small": 2}, 12, 4, 4),
        )

    def test_reduced_layout(self):
        ranks = plan([GPU(100, 5)] * 2, [Group({"policy": 4, "synthetic": 4}, 3, 10, 2)])
        self.assertEqual([r["policy"] for r in reduced_layout(ranks, mixed_iterations=True)], [8, 4])
        with self.assertRaisesRegex(ValueError, "Unequal batches"):
            reduced_layout(ranks, mixed_iterations=False)
        del ranks[0].items["synthetic"]
        with self.assertRaisesRegex(ValueError, "same set"):
            reduced_layout(ranks, mixed_iterations=True)

    def test_invalid_profiles(self):
        for value in (0, -1, float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                Group({"sample": 1}, 1, 1, value)
        with self.assertRaises(ValueError):
            plan([GPU(50, 0)] * 2, [Group({"sample": 1}, 1, 8, 2)])

    @patch("torch.cuda.set_per_process_memory_fraction")
    @patch("torch.cuda.memory_reserved", return_value=2 << 20)
    @patch("torch.cuda.mem_get_info")
    def test_device_guard(self, info, reserved, set_fraction):
        (assignment,) = plan([GPU(80, 10)], [Group({"sample": 1}, 1, 60, 1)])
        info.return_value = (75 << 20, 100 << 20)
        with self.assertRaisesRegex(RuntimeError, "requires 85"):
            Monitor(assignment)
        set_fraction.assert_not_called()
        info.return_value = (90 << 20, 100 << 20)
        monitor = Monitor(assignment)
        set_fraction.assert_called_with(0.72)
        info.return_value = (19 << 20, 100 << 20)
        with self.assertRaisesRegex(RuntimeError, "requires 81"):
            monitor.check()
