# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Manage deformable episode sources, checkpoints and acceptance rules for each training rank."""

from collections import Counter

import torch

from ..data.mixed import MixedDataset
from .quality import UnsafeStart, collapsed, screen_start


class DataManager:
    """Sample an episode for a slot. The pool supplies its schedule and builds the physics state."""

    def __init__(self, dataset, *, saved=None):
        self.dataset = dataset
        self.quality = Counter()
        if saved is not None:
            self.dataset.queue = list(saved["motion_queue"])
            self.quality.update(saved.get("quality", {}))

    def checkpoint(self):
        """Keep the original pool keys so previous training runs can resume."""
        return {"motion_queue": list(self.dataset.queue), "quality": dict(self.quality)}

    def sample_episode(self, generator, steps, dt, build):
        return build(self.dataset.sample(generator, steps=steps, dt=dt))

    def check_start(self, episode):
        """Legacy recipes accept the initial pose as sampled."""

    def screen_completed(self, episodes, completed, *, selected_count, max_edge_ratio):
        """Legacy recipes defer edge checks until after the update."""
        return completed

    def failed_after_step(self, model, positions, train):
        ratios = model.edge_ratios(positions)
        return (ratios > train.max_edge_ratio).float().mean(-1) > train.max_bad_edge_fraction


class SomaDataManager(DataManager):
    """Keep the v3 source mixture fixed while retrying unsafe starts."""

    def sample_episode(self, generator, steps, dt, build):
        source = self.dataset.choose_source(generator)
        sequence = None
        for attempt in range(32):
            if sequence is None:
                sequence = source.sample(generator, steps=steps, dt=dt)
            try:
                episode = build(sequence)
            except UnsafeStart as error:
                self.quality["rejected_" + str(error)] += 1
                # A curved garment can pass with a different material. Retain its motion for eight tries.
                if sequence.source != "soma_v3" or str(error) != "stored_energy" or attempt % 8 == 7:
                    sequence = None
                continue
            self.quality["accepted_" + episode.sequence.source] += 1
            return episode
        raise RuntimeError(f"No safe v3 episode in 32 draws: {self.quality}")

    def check_start(self, episode):
        screen_start(episode)

    @torch.no_grad()
    def screen_completed(self, episodes, completed, *, selected_count, max_edge_ratio):
        """Reject failed physical steps before they contribute to the backward pass."""
        self.quality["invalid_proposal"] += selected_count - len(completed)
        indices, checks = [], []
        for index, result in completed:
            episode = episodes[index]
            if episode.state.iteration + 1 == episode.solver.config.iterations:
                model = episode.solver.model
                x = result.positions[None]
                broken = model.edge_ratios(x).amax(-1) > max_edge_ratio
                checks.append(broken | collapsed(model, episode.sequence, x))
                indices.append(index)
        if not checks:
            return completed
        rejected = {i for i, bad in zip(indices, torch.cat(checks).tolist(), strict=True) if bad}
        for index in rejected:
            self.quality["failed_" + episodes[index].sequence.source] += 1
        return [(index, result) for index, result in completed if index not in rejected]

    def failed_after_step(self, model, positions, train):
        # The stricter per-object checks already ran before backpropagation.
        return None


def make_data_manager(data, seed, physics, *, saved=None):
    """Use the recipe even for procedural-only batches where no garment cache is opened."""
    cls = SomaDataManager if data.soma_root is not None else DataManager
    return cls(MixedDataset(data, seed, physics), saved=saved)
