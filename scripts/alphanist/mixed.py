# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Mix solver iteration indices while replaying each world's native AlphaNIST substeps in order."""

from copy import copy

import torch
import warp as wp
from embodied import A8_BUDGETS
from pilot import Trainer


def schedule(worlds, generator):
    """Shuffle the same budgets independently. Equal sums keep every rank in lockstep."""
    device = generator.device
    choices = torch.tensor(A8_BUDGETS, device=device)
    order = torch.rand((worlds, len(choices)), device=device, generator=generator).argsort(dim=1)
    budgets = choices[order]
    ends = budgets.cumsum(dim=1)
    ticks = torch.arange(sum(A8_BUDGETS), device=device).expand(worlds, -1).contiguous()
    frame = torch.searchsorted(ends, ticks, right=True)
    stage = ticks - (ends - budgets).gather(1, frame) + 1
    return frame.T, stage.T, budgets.gather(1, frame).T


class NativeWindow:
    """Store the assembled pyramidal problems on device. Never write into the live solver's state."""

    def __init__(self, solver):
        self.shadow = copy(solver)
        live = solver.mjw_data
        data = self.shadow.mjw_data = copy(live)
        data.efc = copy(live.efc)
        self.fields = []
        # The model, world index and DOF layout stay fixed. Only the time index changes.
        for src, dst, inputs, outputs in (
            (live, data, "ne nf nefc M qpos qacc_warmstart qacc_smooth qfrc_smooth", "qacc qfrc_constraint"),
            (live.efc, data.efc, "type id D aref frictionloss J J_rowadr J_rownnz J_colind", "Ma state force"),
        ):
            for name in inputs.split():
                array = getattr(src, name)
                if not array.size:
                    continue
                x = wp.to_torch(array)
                if x.shape[0] != live.nworld:
                    raise ValueError(f"Expected a world dimension on MJWarp {name}")
                y = wp.empty_like(array)
                setattr(dst, name, y)
                self.fields.append((x, x.new_empty((len(A8_BUDGETS), *x.shape)), wp.to_torch(y)))
            for name in outputs.split():
                setattr(dst, name, wp.zeros_like(getattr(src, name)))
        self.shadow._acceleration = wp.to_torch(data.qacc)
        device = self.shadow._acceleration.device
        self.world = torch.arange(live.nworld, device=device)
        self.resets = torch.empty((len(A8_BUDGETS), live.nworld), device=device, dtype=torch.bool)

    def capture(self, index):
        for live, queue, _ in self.fields:
            queue[index].copy_(live)
        pending = self.shadow.optimizer.pending_resets
        self.resets[index].copy_(pending)
        pending.zero_()

    def load(self, frame, starting):
        """Warm-start new solves and transport their history exactly once per substep."""
        index = frame * len(self.world) + self.world
        for _, queue, dst in self.fields:
            torch.index_select(queue.flatten(0, 1), 0, index, out=dst)
        solver = self.shadow
        optimizer = solver.optimizer
        optimizer.reset_now(starting & self.resets[frame, self.world])
        optimizer.active = ~optimizer.frozen
        # _start operates on whole batches. Preserve ongoing iterates and avoid re-rotating their history.
        acceleration = solver._acceleration.clone()
        history = optimizer.history.clone()
        # The shadow owns the shuffled physical rows, including each world's current contacts.
        optimizer.constraint_data = solver.mjw_data
        solver._start(optimizer)
        solver._acceleration.copy_(torch.where(starting[:, None], solver._acceleration, acceleration))
        optimizer.history.copy_(torch.where(starting[:, None, None, None], optimizer.history, history))
        solver._objective()


class MixedTrainer(Trainer):
    """Train one shared G2 on different iteration indices in the same gradient update."""

    def setup(self, solver, seed):
        optimizer = solver.optimizer
        if not optimizer.direct_log_feedback or not hasattr(solver._native, "_mul_jac_vec"):
            raise ValueError("Mixed training requires G2 v10 and MJWarp 4")
        if solver._context.compact_d_full is not None:
            raise ValueError("Mixed training requires uncompressed MJWarp coordinates")
        device = optimizer.log.device
        self.worlds = len(optimizer.log)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        optimizer.frozen = torch.zeros(self.worlds, dtype=torch.bool, device=device)
        optimizer.pending_resets = torch.zeros_like(optimizer.frozen)
        self.window = NativeWindow(solver)
        self.buffered = 0
        self.counts = torch.zeros(max(A8_BUDGETS) + 1, dtype=torch.long, device=device)
        self.samples = torch.zeros_like(self.counts)
        self.mixed = self.counts.new_zeros(())
        self.assets = None
        self.scenes = ()
        self.windows = 0

    def _iterate(self, solver):
        self.window.capture(self.buffered)
        self.buffered += 1
        if self.buffered < len(A8_BUDGETS):
            return
        self.buffered = 0
        window_start = len(self.metrics)
        scene = None
        companion = None
        if self.scenes or self.assets is not None:
            if self.assets is None:
                scene = self.scenes[self.windows % len(self.scenes)]
            else:
                scene = self.assets.select_scene(self.windows, self.scenes)
            scene.collect(self.synthetic_dt)
            companion = scene.window.shadow
            frames, stages, _ = schedule(scene.worlds, scene.schedule_generator)
        self.windows += 1
        ticks = zip(*schedule(self.worlds, self.generator), strict=True)
        for tick, (frame, stage, budget) in enumerate(ticks):
            starting = stage == 1
            self.counts.scatter_add_(0, budget, starting.long())
            self.window.load(frame, starting)
            previous = len(self.metrics)
            if scene is not None:
                scene.window.load(frames[tick], stages[tick] == 1)
            self.train_iteration(self.window.shadow, None, companion)
            if len(self.metrics) > previous:
                if scene is not None:
                    scene.samples.scatter_add_(0, stages[tick], companion.optimizer.active.long())
                active = solver.optimizer.active
                self.samples.scatter_add_(0, stage, active.long())
                self.mixed += (
                    torch.where(active, stage, 0).amax() > torch.where(active, stage, max(A8_BUDGETS) + 1).amin()
                )
            if self.complete:
                break
        if len(self.metrics) == window_start:
            raise RuntimeError("No valid training updates during a full mixed window")

    def statistics(self):
        counts = torch.cat((self.counts, self.samples, self.mixed.view(1)))
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts)
        budgets, samples, mixed = counts.split([len(self.counts), len(self.samples), 1])
        results = {
            "training_schedule": "mixed_per_substep",
            "training_budget_counts": budgets.tolist(),
            "active_samples_by_iteration": samples.tolist(),
            "mixed_rank_updates": mixed.item(),
        }
        if self.scenes:
            results["synthetic_scenes"] = {scene.name: scene.statistics() for scene in self.scenes}
        if self.assets is not None:
            results["asset_scenes"] = self.assets.statistics()
        return results
