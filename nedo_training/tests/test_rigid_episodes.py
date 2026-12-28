# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check scene schedules without a solver or GPU."""

import csv
import tempfile
import unittest
from pathlib import Path
from random import Random

import numpy as np
from rigid_data.episodes import DEFAULT_RANGES, SceneTiming, read_timings


class TestSceneTiming(unittest.TestCase):
    def test_ranges(self):
        plan = read_timings()
        with DEFAULT_RANGES.with_name("maximal.csv").open() as stream:
            self.assertFalse({row["name"] for row in csv.DictReader(stream)} - plan.keys())
        self.assertEqual(plan["scene_pyramid"].sim_max_s, 10)
        self.assertLess(plan["synthetic/impact"].pre_max_s, plan["scene_pyramid"].pre_max_s)
        with self.assertRaises(KeyError):
            _ = plan["typo"]

    def test_independent_draws_and_reproducibility(self):
        timing = SceneTiming(0, 0.3, 0.02, 5, 0.25)
        rng = Random(23)
        samples = np.array([timing.sample(rng, 0.001) for _ in range(5000)])
        self.assertEqual(tuple(samples[0]), timing.sample(Random(23), 0.001))
        pre, sim = samples.T
        self.assertTrue(((0 <= pre) & (pre <= 300)).all())
        self.assertTrue(((20 <= sim) & (sim <= 5000)).all())
        self.assertAlmostEqual(float(np.mean(pre == 0)), 0.25, delta=0.025)
        self.assertLess(abs(np.corrcoef(pre, sim)[0, 1]), 0.05)

    def test_rounding_at_actual_timestep(self):
        # Both phases use full physical steps. Pre-roll never consumes the simulated training interval.
        t = SceneTiming(0.0101, 0.0102, 0.0201, 0.0202, 0)
        self.assertEqual(t.sample(Random(8), 0.001), (11, 21))
        self.assertEqual(t.sample(Random(8), 0.01), (2, 3))
        self.assertEqual(t.sample(Random(8), 0.03), (1, 1))
        for dt in (0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                t.sample(Random(), dt)

    def test_invalid_recipe(self):
        for args in (
            (-1, 2, 1, 2, 0),
            (1, 0, 1, 2, 0),
            (0, 1, 0, 1, 0),
            (0, 1, 3, 2, 0),
            (0, 2, 1, float("inf"), 0),
            (0, 2, 1, 2, 1.1),
        ):
            with self.assertRaises(ValueError):
                SceneTiming(*args)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.csv"
            header, row = DEFAULT_RANGES.read_text().splitlines()[:2]
            path.write_text(f"{header}\n{row}\n{row}\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_timings(path)
