"""Independently detect face intersections in the saved Newton triangle mesh with CGAL."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from igl.copyleft.cgal import remesh_self_intersections

ROOT = Path("data/banquet/fingers")


def intersecting_pairs(points, triangles):
    return remesh_self_intersections(
        points.astype(np.float64), triangles.astype(np.int64, copy=False), detect_only=True
    )[2]


def counts(batch):
    positions, triangles = batch
    return [len(intersecting_pairs(p, triangles)) for p in positions]


def inspect_mesh(name, trace=False, workers=6):
    with np.load(ROOT / f"{name}.npz") as data:
        tri = data["triangles"].astype(np.int64)
        frames = data["cloth"].reshape(len(data["cloth"]), -1, 3)
        if trace:
            samples = np.load(ROOT / f"{name}-trace.npy", mmap_mode="r")
            if len(samples) != len(data["contact"]) or not np.array_equal(samples[1::36], frames):
                raise ValueError(f"{name} has a missing or stale substep trace")
        else:
            samples = frames
    if not np.isfinite(samples).all():
        raise ValueError(f"{name} has nonfinite positions")
    batches = ((samples[i : i + 48], tri) for i in range(0, len(samples), 48))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = np.concatenate(list(pool.map(counts, batches)))
    bad = np.flatnonzero(result)
    print(f"{name}  {len(bad)} / {len(samples)} intersecting samples, peak {result.max()} pairs, first {bad[:5]}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    checks = [inspect_mesh(name, args.trace, args.workers) for name in args.names]
    if any(check.any() for check in checks):
        raise SystemExit(1)
