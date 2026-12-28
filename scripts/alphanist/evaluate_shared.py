# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure both residual channels at fixed budgets on held-out native manipulation problems."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp
from asset_replay import RecordedProblem, RecordedWindow
from joint_optimizer import SharedJointOptimizer


def summarize(start, final):
    good = np.isfinite(start) & (start > 0) & np.isfinite(final)
    ratio = final[good] / start[good]
    return {
        "total": len(start),
        "zero_start": int((start == 0).sum()),
        "invalid": int((~np.isfinite(start) | ~np.isfinite(final)).sum()),
        "amplified": int((ratio > 1).sum()),
        "below_one_percent": int((ratio < 0.01).sum()),
        "median_remaining_pct": float(100 * np.median(ratio)) if len(ratio) else None,
    }


@torch.no_grad()
def score(path, network):
    with np.load(path, allow_pickle=False) as arrays:
        batch = len(arrays["counts"])
        problem = RecordedProblem(str(arrays["xml"]), int(arrays["nefc"].max()), batch, network, wp.get_device())
        window = RecordedWindow(problem, arrays, np.arange(batch))
    opt = problem.optimizer
    masks = {"force": opt.slots % 6 < 3, "torque": opt.slots % 6 >= 3}
    stats = {}
    start = torch.ones(batch, device=opt.log.device, dtype=torch.bool)
    for frame in range(12):
        window.load(torch.full_like(start, frame, dtype=torch.long), start)
        initial = problem.last_residual.double().clone()
        for k in range(1, 31 if frame == 11 else 21):
            before = problem._acceleration.clone()
            direction, logs = opt(problem.last_residual)
            scale = logs.exp().index_select(1, opt.scale_groups)
            problem._acceleration.add_(direction * scale)
            problem._commit_direct(opt, None, before, scale, logs)
            problem._objective()
            if frame == 11 and k in (10, 15, 20, 30):
                end = problem.last_residual.double()
                stats[k] = {
                    name: summarize(initial[:, mask].norm(dim=1).cpu().numpy(), end[:, mask].norm(dim=1).cpu().numpy())
                    for name, mask in masks.items()
                    if mask.any()
                }
    return stats


def main():
    directory, checkpoint, out = map(Path, sys.argv[1:])
    wp.init()
    wp.set_device("cuda:0")
    with torch.cuda.stream(torch.cuda.Stream()):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
        net = SharedJointOptimizer(
            [("free",)],
            checkpoint,
            width=128,
            mlp_width=192,
            absolute_scale=True,
            previous_scale=True,
            scale_by="embodiment",
        ).weights.cuda()
        result = {"checkpoint": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "validation": {}}
        for path in sorted(directory.glob("*.npz")):
            result["validation"][path.stem] = score(path, net)
            print("Validation", path.stem, result["validation"][path.stem][20], flush=True)
            out.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
