# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Adapt shared GPU assignments to resident episodes and the samples selected at each update."""

import os
from dataclasses import replace

import torch
import torch.distributed as dist


def local_config(config, assignment):
    counts = assignment.items
    if not {"slots", "samples"} <= counts.keys() <= {"slots", "samples", "static"}:
        raise ValueError("Deformable placement requires slots and samples, with optional static slots")
    train = replace(
        config.train,
        environment_slots=counts["slots"],
        sequence_mean_samples=counts["samples"],
        static_body_slots=counts.get("static", config.train.static_body_slots),
    )
    return replace(config, train=train)


def reduce_samples(network, contributed, selected_total):
    """Average over selected samples. Rejected samples contribute zero, even on an empty rank."""
    params = [p for p in network.parameters() if p.requires_grad]
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    # Preserve None for parameters unused everywhere, so AdamW does not decay them.
    flags = params[0].new_tensor([bool(contributed), *(p.grad is not None for p in params)])
    flat = torch.cat([flags, *(g.flatten() for g in grads)])
    dist.all_reduce(flat)
    if not flat.isfinite().all().item():
        return False, False
    count, *used = flat[: len(flags)].tolist()
    values = flat[len(flags) :].div_(selected_total)
    for param, present, chunk in zip(params, used, values.split([p.numel() for p in params]), strict=True):
        param.grad = chunk.view_as(param) if present else None
    return True, bool(count)


class Placement:
    def __init__(self, path, config):
        from nedo_placement import load_plan  # noqa: PLC0415
        from nedo_placement.monitor import Monitor  # noqa: PLC0415

        self.rank = int(os.environ.get("RANK", "0"))
        ranks = load_plan(path, int(os.environ.get("WORLD_SIZE", "1")))
        configs = [local_config(config, r) for r in ranks]
        self.config = configs[self.rank]
        self.layout = [r.items for r in ranks]
        self.total = sum(c.train.sequence_mean_samples for c in configs)
        self.monitor = Monitor(ranks[self.rank])

    def reduce(self, network, contributed):
        if self.monitor.profile:
            self.monitor.begin_reduce()
        result = reduce_samples(network, contributed, self.total)
        if self.monitor.profile:
            self.monitor.end_reduce()
        return result

    def start(self, network, step, steps):
        if len(self.layout) > 1:
            starts = [None] * len(self.layout)
            dist.all_gather_object(starts, (step, steps, self.layout))
            if any(state != starts[0] for state in starts):
                raise ValueError("All ranks must use the same checkpoint step, schedule and layout")
            for param in network.parameters():
                dist.broadcast(param.detach(), src=0)
