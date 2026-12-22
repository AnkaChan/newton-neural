# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check GPU budgets outside captured work. Optionally time gradient synchronization."""

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch


class Monitor:
    """One trainer process owns one device. The device budget includes non-Torch allocations."""

    def __init__(self, assignment):
        self.assignment = assignment
        self.last = None
        self.peak = 0
        self.profile = os.getenv("NEDO_PROFILE_PLACEMENT") == "1"
        self.sync_seconds = 0.0
        self.trial = os.getenv("NEDO_TRIAL_DIR")
        self.check(startup=True)
        self.initial_mib = self.peak
        print(json.dumps(dict(event="placement", **asdict(assignment))), flush=True)  # noqa: T201

    def check(self, startup=False):
        free, total = torch.cuda.mem_get_info()
        used = total - free
        self.peak = max(self.peak, used / 2**20)
        rank = self.assignment
        limit = rank.limit_mib * 2**20
        required = used
        if startup:
            required = max(used, rank.base_mib * 2**20) + (rank.estimated_mib - rank.base_mib) * 2**20
        if limit > total or required > limit:
            raise RuntimeError(
                f"Rank {rank.rank}: requires {required / 2**20:.1f} MiB, limit {rank.limit_mib} MiB, "
                f"physical {total / 2**20:.1f} MiB"
            )
        # Warp and simulator allocations bypass the torch allocator. Account for observed usage.
        outside = max(0, used - torch.cuda.memory_reserved())
        torch.cuda.set_per_process_memory_fraction((limit - outside) / total)

    def begin_reduce(self):
        torch.cuda.synchronize()
        self.start = time.perf_counter()

    def end_reduce(self):
        torch.cuda.synchronize()
        self.sync_seconds += time.perf_counter() - self.start

    def sample(self, step):
        torch.cuda.synchronize()
        now = time.perf_counter()
        self.check()
        if self.last is not None:
            start, previous = self.last
            # Buffered rollouts can have several policy actions between optimizer updates.
            if self.trial and step == previous:
                return
            if step > previous:
                scale = 1000 / (step - previous)
                record = {
                    "event": "placement_sample",
                    "rank": self.assignment.rank,
                    "step": step,
                    "ms_per_step": (now - start) * scale,
                    "peak_sampled_mib": self.peak,
                }
                if self.profile:
                    record.update(
                        gradient_sync_ms=self.sync_seconds * scale, other_ms=(now - start - self.sync_seconds) * scale
                    )
                if self.trial:
                    with (Path(self.trial) / f"rank-{self.assignment.rank}.jsonl").open("a") as stream:
                        print(
                            json.dumps({**record, "previous": previous, "initial_mib": self.initial_mib}), file=stream
                        )
                print(json.dumps(record), flush=True)  # noqa: T201
        self.last = (now, step)
        self.sync_seconds = 0.0
