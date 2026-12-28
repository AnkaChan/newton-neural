# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise core identity, split isolation and mixing without either solver runtime."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from rigid_data.core import Window, read_index, summary, validate, write_index
from rigid_data.recipe import load_epoch, training_epoch


class TestRigidData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.windows = read_index()

    def plan(self, solver="reduced", count=5, flagged=False):
        return training_epoch(
            self.windows,
            solver=solver,
            batch_size=7,
            seed=3,
            include_flagged=flagged,
            private_batches={solver + "/assets": count},
        )

    def test_inventory(self):
        manifest = json.loads((Path(__file__).parents[1] / "rigid_data/dec28.json").read_text())
        self.assertEqual(summary(self.windows), {k: manifest[k] for k in ("fr3", "harp")})
        self.assertEqual(len(self.windows), 9960)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.csv"
            write_index(self.windows, path)
            self.assertEqual(self.windows, read_index(path))

    def test_matching_core_and_tail_batches(self):
        def core(plan):
            return [w.key for batch in plan for w in batch.windows]

        reduced = self.plan()
        maximal = self.plan("maximal", count=13)
        self.assertEqual(core(reduced), core(maximal))
        self.assertEqual(len(core(reduced)), 5584)
        self.assertEqual(len(set(core(reduced))), 5584)
        self.assertEqual(len(core(self.plan(flagged=True))), 5904)
        self.assertEqual(sum(b.source == "maximal/assets" for b in maximal), 13)
        for batch in reduced:
            self.assertLessEqual(len({w.group for w in batch.windows}), 1)
            for w in batch.windows:
                self.assertEqual(w.split, "train")
                self.assertFalse(w.flags)

    def test_separate_providers(self):
        plan = self.plan()
        stream = load_epoch(plan, solver="reduced", core=len, private={"reduced/assets": lambda: "private"})
        self.assertEqual(sum(value == "private" for _, value in stream), 5)
        with self.assertRaises(ValueError):
            next(load_epoch(plan, solver="maximal", core=len, private={}))
        with self.assertRaises(ValueError):
            training_epoch(
                self.windows,
                solver="maximal",
                batch_size=2,
                seed=1,
                include_flagged=False,
                private_batches={"reduced/assets": 1},
            )

    def test_alignment_and_leakage(self):
        row = Window("harp", "surface", 0, "train", 1, 21, 1 / 240)
        with self.assertRaises(ValueError):
            validate([row, replace(row, task="shared", split="test")])
        with self.assertRaises(ValueError):
            validate([row, replace(row, index=2, start=32)])
        validate([row, replace(row, index=2, start=33)])


if __name__ == "__main__":
    unittest.main()
