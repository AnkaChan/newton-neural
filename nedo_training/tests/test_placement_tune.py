# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check automatic batch selection and failure handling without training on a GPU."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nedo_placement import load_plan
from nedo_placement.tune import tune


class TestTune(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.args = SimpleNamespace(
            trainer="deformable", out=Path(temp.name) / "trial", limit_mib=100, gpus=2, per_gpu=[1, 2, 4]
        )
        self.command = ["trainer", "--output", "{output}"]

    @staticmethod
    def trial(command, **kwargs):
        folder = Path(kwargs["env"]["NEDO_TRIAL_DIR"])
        n = int(folder.name)
        assert command[2] == str(folder / "run")
        assert command[-2:] == ["--steps", "50"]
        assert load_plan(folder / "plan.json", 2)[0].items == {"slots": 2 * n, "samples": n}
        # Rank 0 alone would favor four units. Rank 1 makes two the best global choice.
        for rank, ms in enumerate([8, {1: 12, 2: 15, 4: 40}[n]]):
            with (folder / f"rank-{rank}.jsonl").open("w") as stream:
                for start, end, ms_per_step in [(0, 10, 1000 * n * n), (10, 20, ms + 3), (20, 50, ms - 1)]:
                    row = {
                        "previous": start,
                        "step": end,
                        "ms_per_step": ms_per_step,
                        "initial_mib": 10,
                        "peak_sampled_mib": 10 + 20 * n,
                    }
                    print(json.dumps(row), file=stream)
        return SimpleNamespace(returncode=0)

    def test_selects_by_throughput(self):
        with patch("subprocess.run", side_effect=self.trial):
            tune(self.args, self.command)
        chosen = load_plan(self.args.out / "world-plan.json", 2)
        self.assertEqual(chosen[0].items, {"slots": 4, "samples": 2})
        self.assertEqual(chosen[1].estimated_mib, 50)
        self.assertEqual(chosen[1].compute_ms, 15)
        with self.assertRaises(FileExistsError):
            tune(self.args, self.command)

    def test_does_not_launch_over_budget(self):
        self.args.limit_mib = 45
        with patch("subprocess.run", side_effect=self.trial) as run:
            tune(self.args, self.command)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(load_plan(self.args.out / "world-plan.json")[0].estimated_mib, 30)

    def test_oom_preserves_the_measured_plan(self):
        def run(command, **kwargs):
            if Path(kwargs["env"]["NEDO_TRIAL_DIR"]).name == "1":
                return self.trial(command, **kwargs)
            print("CUDA out of memory", file=kwargs["stdout"])
            return SimpleNamespace(returncode=1)

        with patch("subprocess.run", side_effect=run):
            tune(self.args, self.command)
        self.assertEqual(load_plan(self.args.out / "world-plan.json")[0].items["samples"], 1)

    def test_propagates_unrelated_failures(self):
        with (
            patch("subprocess.run", return_value=SimpleNamespace(returncode=1)),
            self.assertRaisesRegex(RuntimeError, "Trial failed"),
        ):
            tune(self.args, self.command)
        self.assertFalse((self.args.out / "world-plan.json").exists())
