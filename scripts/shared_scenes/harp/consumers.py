# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check both solver interfaces with the same recorded inputs. Never update network weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
from adapters import MaximalBatch
from harp.elliptic import ReducedBatch
from harp.maximal import check_fk, maximal_source
from harp.scene_io import COUNTS, Episode
from leco._src.nn.network import LearnedOptimizer
from leco._src.rigid.energy import contact_points


def verify(ep, net, device):
    src = maximal_source(ep)
    err = check_fk(ep, src)
    if np.any(err > [3e-6, 3e-6, 2e-4]):
        raise ValueError(("FK", ep.cfg["name"], ep.cfg["id"], err))
    batch = MaximalBatch(src, net, 1, device, timestep=ep.cfg["dt"])
    peaks = []
    for i in range(0, len(ep.frames), 12):
        sim = batch.reset([i])
        c = sim.context.contacts
        a, b = contact_points(c, *sim.candidate)
        depth = c.margin - ((b - a) * c.normal).sum(-1)
        if not torch.isfinite(depth).all():
            raise ValueError("Nonfinite contacts")
        peaks.append(float(depth.max()) if len(depth) else 0.0)
        after, valid = sim.iterate()
        if not valid.all() or not torch.isfinite(sim.before).all():
            raise ValueError(("Maximal iteration", i))
        after.sum().backward()
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise ValueError("Maximal backward")
        net.zero_grad(set_to_none=True)
    initial = np.asarray(src.builder.body_inertia).reshape(-1, 3, 3)
    return {
        "runtime_inertia_change": float(np.max(abs(batch.sim.model.inertia.cpu().numpy() - initial))),
        "fk": err.tolist(),
        "peak_depth_mm": 1000 * max(peaks),
        "windows": len(peaks),
        "bodies": src.bodies,
        "shapes": len(src.builder.shape_body),
        "inertia_change": float(
            np.max(abs(batch.newton.body_inertia.numpy() - np.asarray(src.builder.body_inertia).reshape(-1, 3, 3)))
        ),
    }


def check_reduced(ep, checkpoint, device, weights=None):
    with wp.ScopedDevice(device), torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))):
        reduced = ReducedBatch(ep, np.arange(0, len(ep.times), 12), device=device)
        opt = reduced.bind(ep, checkpoint, weights=weights)
        opt.zero_grad(set_to_none=True)
        warm = reduced.inputs["warm"]
        cost, grad, _ = reduced.evaluate(warm)
        smooth, _, _ = reduced.evaluate(reduced.acc_smooth)
        a = torch.where((cost < smooth)[:, None], warm, reduced.acc_smooth)
        _, g, _ = reduced.evaluate(a)
        direction, logs = opt(g.float())
        step = direction * logs.exp().index_select(1, opt.scale_groups)
        new_cost, _, _ = reduced.evaluate(a + step)
        for field in (cost, grad, step, logs, new_cost):
            if not torch.isfinite(field).all():
                raise ValueError("G2 iteration")
        new_cost.sum().backward()
        grads = [p.grad for p in opt.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(q).all() for q in grads):
            raise ValueError("G2 backward")
        return {"windows": len(new_cost), "max_abs_step": step.detach().abs().max().item()}, opt.weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--names", choices=list(COUNTS), nargs="+", default=list(COUNTS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--indices", type=int, nargs="+")
    args = parser.parse_args()
    wp.init()
    torch.manual_seed(1228)
    net = LearnedOptimizer(
        width=192, vector_size=6, use_pin_feature=False, rigid_baseline=True, history_window=3, scale_split=True
    ).to(args.device)
    weights = None
    for name in args.names:
        for i in args.indices or range(COUNTS[name]):
            if not 0 <= i < COUNTS[name]:
                raise IndexError((name, i))
            target = args.base / "consumers" / name / f"{i}.json"
            g2 = args.base / "g2" / name / f"{i}.json"
            if args.resume and target.exists() and g2.exists():
                continue
            ep = Episode(args.base, name, i)
            if not (args.resume and g2.exists()):
                result, weights = check_reduced(ep, args.checkpoint, args.device, weights)
                g2.parent.mkdir(parents=True, exist_ok=True)
                print("G2", name, i, result)
                g2.write_text(json.dumps(result, indent=2) + "\n")
            if not (args.resume and target.exists()):
                result = verify(ep, net, args.device)
                target.parent.mkdir(parents=True, exist_ok=True)
                print("PAIR", name, i, result)
                target.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
