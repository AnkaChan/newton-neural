# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Derive row-exact reduced windows and aligned maximal initial states from the same native recordings."""

import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from compile_scene import digest
from record import SPLIT, load

LENGTH = 12
WINDOWS = 20


def select(x, seed):
    """Cover every phase and contact transitions, then fill uniformly without overlapping windows."""
    rng = np.random.default_rng([8101, seed])
    a = x["phase"]
    edges = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, len(a)]
    starts = [int(rng.integers(i, j - LENGTH + 1)) for i, j in pairwise(edges)]
    signals = np.column_stack([x["normal"] > 0.05, x["ground"] > 0, x["second"] > 0])
    events = np.flatnonzero(np.any(signals[1:] != signals[:-1], axis=1)) + 1
    candidates = []
    if len(events):
        groups = np.split(events, np.flatnonzero(np.diff(events) > LENGTH) + 1)
        candidates = [int(g[0]) - LENGTH // 2 for g in groups]
    candidates = list(rng.permutation(candidates)) + list(rng.permutation(np.arange(0, len(a) - LENGTH, LENGTH)))
    for k in candidates:
        if len(starts) == WINDOWS:
            break
        if k >= 0 and k + LENGTH <= len(a) and min(abs(k - z) for z in starts) >= LENGTH:
            starts.append(int(k))
    assert len(starts) == WINDOWS and min(np.diff(sorted(starts))) >= LENGTH
    return sorted(starts)


def pack(folder):
    import mujoco as mj

    meta, m = load(folder)
    xml = folder / "topology.xml"
    assert digest(xml) == meta["topology"]
    bodies = meta["body_ids"]
    jp, jr = np.zeros((2, 3, m.nv))
    for split in dict.fromkeys(SPLIT.values()):
        data = defaultdict(list)
        counts = []
        hashes = {}
        for seed, group in SPLIT.items():
            if split != group:
                continue
            path = folder / f"{seed:02}.npz"
            hashes[path.name] = digest(path)
            with np.load(path) as raw:
                assert int(raw["seed"]) == seed and str(raw["split"]) == group
                x = {
                    k: raw[k]
                    for k in ("qpos", "qvel", "ctrl", "warm", "qacc", "phase", "normal", "ground", "second", "contacts")
                }
            d = mj.MjData(m)
            for k in select(x, seed):
                counts.append(int(x["contacts"][k : k + LENGTH].sum()))
                for step in range(k, k + LENGTH):
                    mj.mj_resetData(m, d)
                    d.time = step * m.opt.timestep
                    d.qpos[:] = x["qpos"][step]
                    d.qvel[:] = x["qvel"][step]
                    d.ctrl[:] = x["ctrl"][step]
                    d.qacc_warmstart[:] = x["warm"][step]
                    mj.mj_forward(m, d)
                    np.testing.assert_array_equal(d.qacc, x["qacc"][step])
                    for name in ("ne", "nf", "nefc", "M", "qacc_smooth", "qfrc_smooth"):
                        data[name].append(np.array(getattr(d, name)))
                    for name in ("J", "type", "D", "aref", "frictionloss"):
                        v = getattr(d, "efc_" + name)
                        data[name].append((v.reshape(-1, m.nv) if name == "J" else v).copy())
                    for name in ("qpos", "qvel", "ctrl", "phase", "qacc"):
                        data[name].append(x[name][step])
                    data["qacc_warmstart"].append(x["warm"][step])
                    data["seed"].append(seed)
                    data["step"].append(step)
                    data["poses"].append(np.c_[d.xpos[bodies], d.xquat[bodies][:, [1, 2, 3, 0]]])
                    twists = np.empty((len(bodies), 6))
                    for index, bid in enumerate(bodies):
                        mj.mj_jacBodyCom(m, d, jp, jr, bid)
                        twists[index, :3] = jp @ d.qvel
                        twists[index, 3:] = jr @ d.qvel
                    data["twists"].append(twists)
                    targets = np.zeros(m.nu + int(folder.name in ("drawer", "load")))
                    targets[: m.nu] = d.ctrl
                    data["targets"].append(targets)
        arrays = {}
        for key, v in data.items():
            a = np.concatenate(v) if key in ("J", "type", "D", "aref", "frictionloss") else np.asarray(v)
            arrays[key] = a if key == "phase" else a.astype(np.int32 if a.dtype.kind in "iu" else np.float32)
            if key != "phase" and not np.isfinite(arrays[key]).all():
                raise ValueError((folder, key))
        out = folder / f"{split}.npz"
        np.savez(out, xml=xml.read_text(), counts=counts, **arrays)
        (folder / f"{split}.json").write_text(
            json.dumps(
                {
                    "name": folder.name,
                    "split": split,
                    "windows": len(counts),
                    "sha256": digest(out),
                    "episodes": hashes,
                    "model": meta["model"],
                },
                indent=2,
            )
            + "\n"
        )
        print("PACK", folder, split, len(counts), arrays["J"].shape)


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        pack(Path(p))
