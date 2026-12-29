# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# Load the external rigid runtimes independently.
# ruff: noqa: PLC0415
"""Map the same window IDs into native reduced problems or maximal body resets."""

from pathlib import Path

import numpy as np

from .core import LENGTH


def _selection(windows):
    if not windows or any(w.group != windows[0].group or w.dt != windows[0].dt for w in windows):
        raise ValueError("A batch needs one model, split and timestep")
    return windows[0], np.array([w.index for w in windows], dtype=np.int64)


class HarpWindow:
    """Read the recorded elliptic rows at one offset per world without running a different contact generator."""

    def __init__(self, episode, starts, device):
        self.episode = episode
        self.starts = starts
        self.device = device

    def frame(self, offset):
        from harp.elliptic import ReducedBatch

        offset = np.asarray(offset)
        if (
            offset.shape not in ((), self.starts.shape)
            or offset.dtype.kind not in "iu"
            or np.any((offset < 0) | (offset >= LENGTH))
        ):
            raise IndexError("Expected one offset in [0, 12) per window")
        return ReducedBatch(self.episode, self.starts + offset, device=str(self.device))


class CoreReader:
    """Keep only the most recent model resident. Instances and optimizer histories belong to one trainer."""

    def __init__(self, root, solver, network, device):
        if solver not in ("reduced", "maximal"):
            raise ValueError(solver)
        self.root = Path(root)
        self.solver = solver
        self.network = network
        self.device = device
        self.key = None
        self.episode = self.problem = self.batch = None

    def __call__(self, windows):
        first, ids = _selection(windows)
        key = first.group, len(ids)
        if key != self.key:
            self.episode = self.problem = self.batch = None
            self.key = key
        if first.family == "corpus":
            from .corpus.replay import Replay

            if self.episode is None:
                self.episode = Replay(self.root, first, self.solver, self.network, self.device, len(ids))
            return self.episode.load(windows)

        from adapters import MaximalBatch, maximal_source, reduced_window
        from harp.scene_io import Episode

        folder = self.root / "release" / first.task
        if first.family == "harp":
            if self.episode is None:
                self.episode = Episode(self.root / "harp", first.task, first.episode)
        elif first.family != "fr3":
            raise ValueError(first.family)
        if self.solver == "reduced":
            if self.episode is not None:
                return HarpWindow(self.episode, ids * LENGTH, self.device)
            window = reduced_window(folder, self.network, self.device, ids, first.split, self.problem)
            self.problem = window.shadow
            return window
        if self.batch is None:
            if self.episode is None:
                source = maximal_source(folder, first.split)
            else:
                from harp.maximal import maximal_source as from_harp

                source = from_harp(self.episode)
            self.batch = MaximalBatch(source, self.network, len(ids), str(self.device), timestep=first.dt)
        return self.batch.reset(ids * LENGTH)
