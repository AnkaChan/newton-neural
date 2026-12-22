# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Score 12-step held-out robot windows on identical native rows, separate from the training catalog."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
from asset_replay import RecordedProblem
from joint_optimizer import SharedJointOptimizer


@torch.no_grad()
def score(path, network):
    with np.load(path, allow_pickle=False) as archive:
        values = dict(archive)
    b = len(values["starts"])
    cap = int(values["nefc"].max())
    p = RecordedProblem(str(values["xml"]), cap, b, network, wp.get_device(), nnz=values["J"].shape[-1])
    d = p.mjw_data
    opt = p.optimizer
    targets = {}
    for field in ("ne", "nf", "nefc", "M", "qpos", "qacc_warmstart", "qacc_smooth", "qfrc_smooth"):
        targets[field] = wp.to_torch(getattr(d, field))
    for field in ("type", "D", "aref", "frictionloss", "J", "J_colind", "J_rowadr", "J_rownnz"):
        array = wp.to_torch(getattr(d.efc, field))
        targets[field] = array[:, 0] if array.ndim == 3 else array
    inputs = {k: torch.as_tensor(values[k], device=opt.log.device) for k in targets}
    opt.active = torch.ones_like(opt.frozen)
    metrics = {}
    for frame in range(12):
        for k, dst in targets.items():
            src = inputs[k][frame::12]
            if dst.ndim == 2:
                dst = dst[:, : src.size(1)]
            dst.copy_(src)
        p._start(opt)
        p._objective()
        start = p.last_residual.double().norm(dim=1)
        if not (torch.isfinite(start) & (start > 0)).all():
            raise ValueError("Invalid warm start in the evaluation bank")
        # Carry 20-step history until the terminal probe. Longer budgets cannot change later starts.
        for k in range(1, 61 if frame == 11 else 21):
            before = p._acceleration.clone()
            direction, logs = opt(p.last_residual)
            scale = logs.exp().index_select(1, opt.scale_groups)
            p._acceleration.add_(direction * scale)
            p._commit_direct(opt, None, before, scale, logs)
            p._objective()
            if frame == 11 and k in (1, 5, 10, 15, 20, 30, 40, 60):
                absolute = p.last_residual.double().norm(dim=1)
                rel = (absolute / start).cpu().numpy()
                ok = np.isfinite(rel)
                finite = rel[ok]
                metrics[str(k)] = {
                    "states": b,
                    "invalid": int((~ok).sum()),
                    "hit": float(np.mean(ok & (rel < 0.01))),
                    "median_finite": float(np.median(finite)) if len(finite) else None,
                    "relative": [float(x) if np.isfinite(x) else None for x in rel],
                    "initial": start.cpu().tolist(),
                }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64])
    args = parser.parse_args()
    wp.init()
    wp.set_device("cuda:0")
    with torch.cuda.stream(torch.cuda.Stream()):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
        net = SharedJointOptimizer(
            [("free",)],
            args.checkpoint,
            width=128,
            mlp_width=192,
            absolute_scale=True,
            previous_scale=True,
            scale_by="embodiment",
        ).weights.to("cuda")
        result = {
            "model": net.metadata,
            "checkpoint": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "sizes": {},
        }
        for n in args.sizes:
            scores = score(args.bank / f"probe_{n}.npz", net)
            result["sizes"][str(n)] = scores
            print("LINKED", n, scores["20"]["median_finite"], scores["20"]["hit"], flush=True)
            args.output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
