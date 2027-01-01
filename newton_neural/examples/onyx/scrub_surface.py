# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct the surface of the brush bath from SPH positions."""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


def surface(i):
    p = water[i]
    # Anchor the lattice to the basin. A moving splash must not move the
    # sampling grid under the rest of the water. Use a narrower filter to
    # resolve small gaps between the bristles and departing drops.
    dx = 0.0025
    origin = (np.floor(p.min(0) / dx) - 9) * dx
    loc = (p - origin) / dx
    index = loc.astype("i")
    field = np.zeros(index.max(0) + 8, "f")
    for off in np.ndindex(2, 2, 2):
        w = np.prod(np.where(off, loc - index, 1 + index - loc), axis=1)
        np.add.at(field, tuple((index + off).T), (0.007 / dx) ** 3 * w)
    field = gaussian_filter(field, 1.36)
    v, f, _, _ = marching_cubes(field, 0.34, gradient_direction="ascent")
    if np.sum(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * v[f[:, 0]]) < 0:
        f = f[:, ::-1].copy()
    a, b = f.ravel(), np.roll(f, 1, 1).ravel()
    deg = np.bincount(a)[:, None].clip(1)
    for _ in range(2):
        avg = np.column_stack([np.bincount(a, weights=v[b, j]) for j in range(3)]) / deg
        v = 0.53 * v + 0.47 * avg
    np.savez(out / f"{i:04d}.npz", v=(origin + dx * v).astype("f"), f=f)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    out = root / "surface"
    out.mkdir(exist_ok=True)
    data = np.load(root / "sim.npz")
    water = data["pos"][:, int(data["first"]) :]
    with Pool(6) as pool:
        pool.map(surface, range(len(water)))
