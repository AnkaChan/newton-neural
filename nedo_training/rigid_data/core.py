# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Index recorded physics windows without importing either training runtime."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LENGTH = 12
FR3 = (
    "baton",
    "carry",
    "cylinder",
    "divider",
    "drawer",
    "handover",
    "load",
    "payload",
    "place",
    "push",
    "socket",
    "stack",
)
HARP = {"surface": 57, "shared": 57, "fmb9": 32, "furn4": 64}
SPLITS = ("development", "train", "validation", "test", "stress", "holdout")


@dataclass(frozen=True)
class Window:
    """Identify a window in both the raw episode and the solver-specific packed arrays."""

    family: str
    task: str
    episode: int
    split: str
    index: int
    start: int
    dt: float
    flags: tuple[str, ...] = ()

    @property
    def key(self):
        return self.family, self.task, self.episode, self.start

    @property
    def group(self):
        # FR3 packs all seeds of one split. HARP and corpus use one model per episode.
        return self.family, self.task, self.split, self.episode if self.family in ("harp", "corpus") else None


def _json(path):
    return json.loads(path.read_text())


def _csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _fr3(root):
    for task in FR3:
        folder = root / "release" / task
        meta = _json(folder / "model.json")
        trials = {entry["seed"]: entry for entry in _json(folder / "audit.json")}
        if set(trials) != set(range(31)) or meta["task"]["name"] != task:
            raise ValueError(f"Bad task inventory: {task}")
        for split in SPLITS:
            manifest = _json(folder / f"{split}.json")
            if (manifest["model"], manifest["name"], manifest["split"]) != (meta["model"], task, split):
                raise ValueError(f"Inconsistent FR3 manifest: {task}/{split}")
            with np.load(folder / f"{split}.npz", allow_pickle=False) as arrays:
                seeds = arrays["seed"].reshape(-1, LENGTH)
                steps = arrays["step"].reshape(-1, LENGTH)
                if len(seeds) != len(arrays["counts"]) or len(seeds) != manifest["windows"]:
                    raise ValueError(f"Incorrect window count: {task}/{split}")
            if not np.all(seeds == seeds[:, :1]) or not np.all(np.diff(steps, axis=1) == 1):
                raise ValueError(f"Broken FR3 sequence: {task}/{split}")
            for i, (seed, start) in enumerate(zip(seeds[:, 0], steps[:, 0], strict=True)):
                record = trials[int(seed)]
                if record["split"] != split or start < 0 or start + LENGTH > record["steps"]:
                    raise ValueError(f"Bad FR3 split or range: {task}/{seed}")
                yield Window("fr3", task, int(seed), split, i, int(start), meta["dt"], tuple(record["flags"]))


def _harp(root):
    folder = root / "harp"
    episodes = _csv(folder / "review/episodes.csv")
    windows = defaultdict(list)
    for row in _csv(folder / "review/windows.csv"):
        windows[row["key"]].append(row)
    expected = {f"{name}/{i}" for name, count in HARP.items() for i in range(count)}
    if set(windows) != expected or {e["key"] for e in episodes} != expected or len(episodes) != len(expected):
        raise ValueError("Incomplete HARP inventory")
    for episode in episodes:
        key = episode["key"]
        task, number = key.split("/")
        idx = int(number)
        split = ("train",) * 8 + ("validation", "test")
        spec = _json(folder / "assembly" / f"{key}.json")
        cfg = _json(folder / "records" / f"{key}.json")
        times = np.asarray(spec["times"]).reshape(-1, LENGTH)
        if any((v["name"], v["id"]) != (task, idx) for v in (spec, cfg)):
            raise ValueError(f"Wrong HARP model: {key}")
        if (
            len(times) != int(episode["windows"])
            or len(times) != len(windows[key])
            or episode["split"] != split[idx % 10]
        ):
            raise ValueError(f"Bad HARP count or split: {key}")
        for i, row in enumerate(windows[key]):
            start = int(row["raw_start"])
            if (int(row["window"]), int(row["packed_start"]), row["split"]) != (i, i * LENGTH, episode["split"]):
                raise ValueError(f"Misaligned HARP index: {key}/{i}")
            if (
                start < 0
                or start + LENGTH > int(episode["steps"])
                or not np.array_equal(times[i], start + np.arange(LENGTH))
            ):
                raise ValueError(f"Broken HARP sequence: {key}/{i}")
            yield Window("harp", task, idx, episode["split"], i, start, cfg["dt"])


def validate(windows):
    """Reject split leakage, duplicate samples and overlapping physics steps."""
    splits = {}
    seen = set()
    for window in windows:
        family, task, episode, start = window.key
        group = "reposing" if family == "harp" and task in ("surface", "shared") else task
        if window.split not in SPLITS or splits.setdefault((family, group, episode), window.split) != window.split:
            raise ValueError(f"Split leakage: {window.key}")
        for step in range(start, start + LENGTH):
            frame = family, task, episode, step
            if frame in seen:
                raise ValueError(f"Overlapping window: {window.key}")
            seen.add(frame)


def read_core(root):
    """Read both sources and retain every split, including unsuccessful and flagged examples."""
    windows = [*_fr3(Path(root)), *_harp(Path(root))]
    validate(windows)
    return windows


def summary(windows):
    return {
        family: {
            "episodes": len({w.key[:3] for w in windows if w.family == family}),
            "windows": dict(Counter(w.split for w in windows if w.family == family)),
            "train_flagged": sum(bool(w.flags) for w in windows if w.family == family and w.split == "train"),
        }
        for family in ("fr3", "harp")
    }


def _inputs(root):
    for task in FR3:
        folder = root / "release" / task
        for name in ("model.json", "audit.json", "native.mjb", "topology.xml"):
            yield folder / name
        for split in SPLITS:
            for suffix in ("json", "npz"):
                yield folder / f"{split}.{suffix}"
    folder = root / "harp"
    for table in ("episodes", "windows"):
        yield folder / "review" / f"{table}.csv"
    for pack in ("scene", "scene_fmb9", "scene_furn4"):
        yield folder / "upstream/live/sim/assets" / f"{pack}.pack.gz"
    for name, count in HARP.items():
        for i in range(count):
            for source in ("records", "assembly"):
                for suffix in ("json", "bin"):
                    yield folder / source / name / f"{i}.{suffix}"


def fingerprint(root):
    """Hash relative names and content of all files required by the two core readers."""
    digest = hashlib.sha256()
    for path in sorted(_inputs(root)):
        with path.open("rb") as stream:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def write_index(windows, path):
    """Write one portable row per episode. Preserve the array offset of every window."""
    groups = defaultdict(list)
    for window in windows:
        groups[window.key[:3]].append(window)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["family", "task", "episode", "split", "dt", "flags", "first_window", "raw_starts"])
        for (family, task, episode), block in groups.items():
            first = block[0]
            if any(w.index != first.index + i or w.split != first.split for i, w in enumerate(block)):
                raise ValueError(f"Nonconsecutive packed indices: {first.key}")
            writer.writerow(
                [
                    family,
                    task,
                    episode,
                    first.split,
                    first.dt,
                    json.dumps(first.flags),
                    first.index,
                    " ".join(str(w.start) for w in block),
                ]
            )


def read_index(path=None):
    """Load window identities without any weights, remote data or simulator dependencies."""
    if path is None:
        path = Path(__file__).with_name("episodes.csv")
    windows = [
        Window(
            row["family"],
            row["task"],
            int(row["episode"]),
            row["split"],
            int(row["first_window"]) + i,
            int(start),
            float(row["dt"]),
            tuple(json.loads(row["flags"])),
        )
        for row in _csv(path)
        for i, start in enumerate(row["raw_starts"].split())
    ]
    validate(windows)
    return windows
