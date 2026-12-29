# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check procedural recordings, solver alignment, and model-level split isolation on the CPU."""

import importlib.util
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
from rigid_data.core import LENGTH
from rigid_data.corpus.bank import generate, read, windows
from rigid_data.corpus.interaction import FAMILIES
from rigid_data.corpus.replay import reduced_arrays
from rigid_data.corpus.scenes import BUILDERS, profiles
from rigid_data.recipe import training_epoch


class TestProfiles(unittest.TestCase):
    def test_shortest_episode_fits(self):
        plan = profiles()
        self.assertEqual(set(plan), {*BUILDERS, *FAMILIES})
        for name, p in plan.items():
            self.assertTrue(0 < p.dt_min_ms <= p.dt_max_ms)
            self.assertGreaterEqual(p.timing.sim_min_s * 1000, LENGTH * p.windows * p.dt_max_ms)
            self.assertTrue(0 < p.mu_min <= p.mu_max <= 2)
            if name in BUILDERS:
                self.assertTrue(0 < p.density_min <= p.density_max)


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Requires MuJoCo")
class TestCorpus(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_every_builder(self):
        for name in BUILDERS:
            with self.subTest(name=name):
                generate(self.root, name, 0, 1)
                block = list(windows(self.root, names=[name]))
                xml, m, states, starts = read(self.root, block[0])
                self.assertNotIn("<asset", xml)
                self.assertEqual(len(block), profiles()[name].windows)
                self.assertTrue(np.all(np.diff(starts) >= LENGTH))
                self.assertTrue(np.isfinite(states).all())
                with closing(sqlite3.connect(self.root / "corpus" / (name + ".sqlite"))) as db:
                    pre, learn = db.execute("SELECT pre, learn FROM episodes").fetchone()
                self.assertGreaterEqual(starts[0], pre)
                self.assertLessEqual(starts[-1] + LENGTH, pre + learn)
                arrays = reduced_arrays(m, states, starts)
                self.assertGreater(arrays["nefc"].sum(), 0)
                self.assertEqual(arrays["J"].shape, (arrays["nefc"].sum(), m.nv))
                np.testing.assert_array_equal(arrays["qpos"][::LENGTH], states[:, : m.nq].astype(np.float32))

    def test_replay_rows(self):
        import mujoco as mj

        generate(self.root, "drawer", 0, 1)
        _, m, states, starts = read(self.root, next(windows(self.root)))
        a = reduced_arrays(m, states[:1], starts[:1])
        d = mj.MjData(m)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = np.split(states[0], [m.nq, m.nq + m.nv, m.nq + 2 * m.nv])
        d.time = starts[0] * m.opt.timestep
        first = 0
        for i in range(LENGTH):
            np.testing.assert_array_equal(a["qacc_warmstart"][i], d.qacc_warmstart.astype(np.float32))
            mj.mj_forward(m, d)
            for key in ("M", "qacc_smooth", "qfrc_smooth"):
                np.testing.assert_array_equal(a[key][i], getattr(d, key).astype(np.float32))
            np.testing.assert_array_equal(a["J"][first : first + d.nefc], d.efc_J.reshape(-1, m.nv).astype(np.float32))
            first += d.nefc
            mj.mj_Euler(m, d)

    def test_resume_split_and_mix(self):
        generate(self.root, "push", 17, 5)
        ids = list(windows(self.root))
        generate(self.root, "push", 18, 2)
        self.assertEqual(ids, list(windows(self.root)))
        self.assertEqual({w.split for w in ids}, {"train", "validation", "test"})
        parts = [list(windows(self.root, shard=i, shards=2)) for i in range(2)]
        self.assertEqual(parts[0] + parts[1], ids)
        plans = []
        for solver in ("maximal", "reduced"):
            batches = training_epoch(
                ids, solver=solver, batch_size=32, seed=10, include_flagged=False, private_batches={}
            )
            self.assertEqual(len(batches), 3)
            self.assertTrue(all(len({w.group for w in b.windows}) == 1 for b in batches))
            plans.append([b.windows for b in batches])
        self.assertEqual(plans[0], plans[1])
        with self.assertRaises(ValueError):
            read(self.root, replace(ids[0], split="test"))
        with closing(sqlite3.connect(self.root / "corpus/push.sqlite")) as db:
            db.execute("UPDATE episodes SET sha='broken'")
            db.commit()
        with self.assertRaises(ValueError):
            read(self.root, ids[0])

    @unittest.skipUnless(os.environ.get("PI_1000"), "Optional PI-1000 cache")
    def test_pi(self):
        for name in FAMILIES:
            generate(self.root, name, 0, 1, Path(os.environ["PI_1000"]))
            _, m, states, starts = read(self.root, next(windows(self.root, names=[name])))
            a = reduced_arrays(m, states[:1], starts[:1])
            self.assertEqual(a["J"].shape, (a["nefc"].sum(), m.nv))
            self.assertTrue(np.any(a["J"]))
