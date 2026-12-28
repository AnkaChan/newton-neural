# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# The trainers live in separate checkouts. Import only the selected runtime.
# ruff: noqa: PLC0415
"""Reuse solver-specific asset pools, preserving their distinct units and reset rules."""

from itertools import count
from pathlib import Path


def reduced_assets(folder, network, device, *, worlds, seed, rank, workers, names):
    """Use the reduced trainer's Newton and HammerInsertion bank at its recorded timestep."""
    from asset_replay import AssetPool

    pool = AssetPool(Path(folder), worlds, network, seed, device, rank, workers)
    if not names or not set(names) <= set(pool.keys):
        raise ValueError("Specify valid reduced asset names")
    steps = count((len(names) * rank) // workers)

    def sample():
        pool._use(names[next(steps) % len(names)])
        pool.collect(pool.manifest["timestep"])
        return pool.window

    return sample


def maximal_assets(folder, network, device, *, worlds, seed, names, horizons):
    """Load selected Newton scenes through the maximal trainer's own sampler and driver."""
    from leco._src.rigid.assets import AssetPool

    if not names or not horizons:
        raise ValueError("Specify the maximal sources and reset horizons")
    pool = AssetPool(network, Path(folder), worlds=worlds, seed=seed, device=str(device), names=names)
    if {source.name for source in pool.sources} != set(names):
        raise ValueError("A requested maximal asset failed to load")

    def sample():
        raw = pool.reset(range(pool.sim.model.worlds), horizons)
        pool.sim.prepare(raw_dof=raw)
        return pool.sim

    return sample
