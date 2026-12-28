# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Inspect the released splits or regenerate one episode without writing into the bank."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from adapters import paired_ids, read_split
from compile_scene import compile_scene, digest
from native_replay import replay
from pack import LENGTH, WINDOWS, select
from record import SPLIT, load, record
from scene import TASKS


def verify(folder):
    meta, m = load(folder)
    seen = set()
    trials = json.loads((folder / "audit.json").read_text())
    for split in dict.fromkeys(SPLIT.values()):
        manifest = json.loads((folder / f"{split}.json").read_text())
        _, store = read_split(folder, split)
        with store as a:
            seed = a["seed"]
            step = a["step"]
            tags = a["phase"]
            fields = {key: a[key] for key in ("qpos", "qvel", "ctrl", "qacc", "qacc_warmstart")}
            assert sum(a["nefc"]) == len(a["J"]) and a["J"].shape[1] == m.nv
            assert a["poses"].shape == (len(seed), len(meta["body_ids"]), 7)
            assert a["twists"].shape == (len(seed), len(meta["body_ids"]), 6)
            assert len(seed) == LENGTH * manifest["windows"]
            assert str(a["xml"]) == (folder / "topology.xml").read_text()
            assert set(seed) == {k for k, s in SPLIT.items() if s == split}
            assert not seen.intersection(seed)
            seen.update(seed)
            for j in sorted(set(seed)):
                p = folder / f"{j:02}.npz"
                assert digest(p) == manifest["episodes"][p.name]
                with np.load(p) as raw:
                    mask = seed == j
                    ids = step[mask]
                    assert str(raw["split"]) == split and int(raw["seed"]) == j
                    assert len(ids) == len(set(ids)) == LENGTH * WINDOWS
                    assert trials[j]["steps"] == len(raw["phase"])
                    np.testing.assert_array_equal(
                        ids.reshape(-1, LENGTH), np.array(select(raw, j))[:, None] + np.arange(LENGTH)
                    )
                    np.testing.assert_array_equal(tags[mask], raw["phase"][ids])
                    for k, v in fields.items():
                        key = "warm" if k == "qacc_warmstart" else k
                        np.testing.assert_array_equal(v[mask], raw[key][ids].astype(np.float32))
    assert seen == set(SPLIT)
    ids, frames = paired_ids(folder, "train", include_flagged=False)
    np.testing.assert_array_equal(frames, ids * LENGTH)
    print("VERIFIED", folder.name, len(seen), "episodes", len(ids), "unflagged train windows")


def rerun(folder, seed, recompile):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / folder.name
        if recompile:
            compile_scene(target, TASKS[folder.name])
        else:
            target.mkdir()
            for f in ("model.json", "native.mjb"):
                shutil.copyfile(folder / f, target / f)
        record(target, seed)
        replay(target, seed)
        file = f"{seed:02}.npz"
        with np.load(folder / file) as a, np.load(target / file) as b:
            assert set(a.files) == set(b.files)
            for name in a.files:
                np.testing.assert_array_equal(a[name], b[name], err_msg=name)
        print("IDENTICAL", folder.name, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("action", choices=["list", "verify", "play", "replay", "run", "rebuild"])
    parser.add_argument("name", choices=list(TASKS), nargs="?")
    parser.add_argument("seed", type=int, choices=list(SPLIT), nargs="?", default=0)
    args = parser.parse_args()
    if args.action == "list":
        for name, task in TASKS.items():
            print(name, task.help)
    elif args.action == "verify":
        for name in [args.name] if args.name else TASKS:
            verify(args.bank / name)
    elif args.name is None:
        parser.error("Select a scene name")
    elif args.action in ("run", "rebuild"):
        rerun(args.bank / args.name, args.seed, args.action == "rebuild")
    else:
        replay(args.bank / args.name, args.seed, show=args.action == "play")


if __name__ == "__main__":
    main()
