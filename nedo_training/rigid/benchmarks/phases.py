"""Coarse phase timing on PyTorch's current stream. Nested spans overlap."""
from collections import defaultdict
from functools import wraps
from time import perf_counter

import torch

from leco._src.nn.network import LearnedOptimizer
from leco._src.rigid import solver
from leco._src.rigid.assets import AssetPool
from leco._src.rigid.contact import NewtonCollider
from leco._src.rigid.scenes import Pool
import multigpu


class PhaseTimers:
    def __init__(self):
        self.samples = defaultdict(list)

    def wrap(self, owner, name, label):
        original = getattr(owner, name)

        @wraps(original)
        def timed(*args, **kwargs):
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            started = perf_counter()
            result = original(*args, **kwargs)
            elapsed = perf_counter() - started
            end.record()
            self.samples[label].append((elapsed, begin, end))
            return result
        setattr(owner, name, timed)

    def install(self):
        for owner, name, label in [
            (solver, "body_gradient", "body_force_and_energy"),
            (solver.RigidSim, "iterate", "complete_proposal"),
            (LearnedOptimizer, "forward_packed", "network_forward"),
            (torch.Tensor, "backward", "proposal_energy_and_network_backward"),
            (torch.optim.AdamW, "step", "adamw"), (torch.optim.Muon, "step", "muon"),
            (multigpu, "synchronize", "pack_reduce_check_unpack"),
            (solver.RigidSim, "prepare", "prepare_including_collision"),
            (NewtonCollider, "detect", "collision_and_unpack"), (NewtonCollider, "unpack", "unpack"),
            (Pool, "reset", "chain_reset"), (AssetPool, "reset", "asset_reset"),
            (torch, "save", "checkpoint_write"),
        ]:
            self.wrap(owner, name, label)

    def results(self):
        torch.cuda.synchronize()
        return {key: dict(calls=len(rows), host_ms=sum(row[0] for row in rows) * 1000,
                          stream_span_ms=sum(a.elapsed_time(b) for _, a, b in rows))
                for key, rows in self.samples.items()}
