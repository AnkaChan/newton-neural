# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Summarize warm timings and the GPU activities in the saved traces without a GPU."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median


def classify(rows, method):
    names = [r[2] for r in rows]
    labels = ["build"] * len(rows)
    if method in ("bvh", "rebuilt"):
        last = max(i for i, s in enumerate(names) if "bvh_refit" in s)
        for i in range(last + 1, len(rows)):
            labels[i] = "output"
        vt, ee = [
            i
            for i, s in enumerate(names)
            if s.startswith(("vertex_triangle_collision_detection", "edge_colliding_edges_detection"))
        ]
    else:
        vt, ee = [i for i, s in enumerate(names) if "query_contacts" in s]
        if method == "upstream":
            second = names.index("grid_centers_extent", vt + 1) - 2
            labels[0] = "output"  # input copy
            for i in range(vt + 1, second):
                labels[i] = "output"
            for i in range(ee + 1, len(names)):
                labels[i] = "output"
        else:
            assert ee == len(rows) - 1
            labels[0] = "output"
            if method == "warp":
                labels[vt - 1] = labels[ee - 1] = "output"
            elif method == "triton":
                labels[ee - 1] = labels[ee - 2] = "output"
        for i, s in enumerate(names):
            if s == "pack_primitives":
                labels[i] = "layout"
    labels[vt], labels[ee] = "vt", "ee"
    return labels


def stages(rows, method):
    labels = classify(rows, method)
    return [
        sum(r[1] for r, l in zip(rows, labels, strict=True) if l == key)
        for key in ("build", "layout", "output", "vt", "ee")
    ]


def read(folder, method):
    with gzip.open(folder / (method + ".json.gz")) as f:
        return json.load(f)


def step(rows, method, n):
    # The query ends in the EE kernel, repeated twice with the same launch sequence.
    stops = [i + 1 for i, r in enumerate(rows) if "edge_colliding_edges_detection" in r[2] or "query_contacts" in r[2]]
    if method != "bvh":
        stops = stops[1::2]
    assert len(stops) == 2
    queries = [sum(stages(rows[i - n : i], method)) for i in stops]
    force = [r[1] for r in rows if "accumulate_self_contact_force" in r[2]]
    assert len(force) == 10
    return [*queries, sum(force), sum(r[1] for r in rows) - sum(queries) - sum(force)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).parent / "results")
    args = parser.parse_args()
    paths = sorted(
        args.root.glob("*/samples.json"), key=lambda path: (path.parent.name != "sheets", len(path.parent.name))
    )
    if not paths:
        parser.error(f"No samples in {args.root}")
    for path in paths:
        data = json.loads(path.read_text())
        print(path.parent.name, "microseconds, median (min to max), wall, sync each, counts")
        for key, r in data.items():
            if isinstance(r, dict) and "event_us" in r:
                a = r["event_us"]
                print(
                    f"{key:20} {median(a):8.2f} ({min(a):8.2f} to {max(a):8.2f}) {median(r['wall_us']):8.2f}",
                    round(median(r.get("sync_wall_us", [0])), 2) or "-",
                    r.get("counts", ""),
                )
        baseline = data["bvh_rows"]
        for method in ("bvh", "warp", "triton", "directed"):
            assert data[method + "_rows"] == baseline
        assert all(r["diff"] == r["overflow"] == 0 for r in baseline)
        for key in ("upstream_rows", "bvh_rows"):
            print(
                key,
                "(total, max, capacity, overflow)",
                [(r["total"], r["max"], r["capacity"], r["overflow"]) for r in data[key]],
            )
        for method in ("bvh", "warp", "triton"):
            checks = data[method + "_step"]["checkpoints"]
            assert all(not r["overflow"] for pair in checks for r in pair)
            print(method, "checkpoint diffs vs upstream", [[r["diff"] for r in pair] for pair in checks])
        if not (path.parent / "bvh.json.gz").exists():
            continue
        print("trace sums in us      build  layout    I/O      VT      EE      | step Q1      Q2  contact   other")
        for method in ("bvh", "rebuilt", "warp", "triton", "directed", "upstream"):
            samples = read(path.parent, method)
            values = [stages(rows, method) for rows in samples]
            if method + "_step" in data:
                for v, rows in zip(values, read(path.parent, method + "_step"), strict=True):
                    v.extend(step(rows, method, len(samples[0])))
            print(f"{method:18}", *(f"{median(x):7.2f}" for x in zip(*values, strict=True)))


if __name__ == "__main__":
    main()
