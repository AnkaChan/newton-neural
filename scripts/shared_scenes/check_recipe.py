# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise actual shared and private inputs with one forward and backward pass, without updating weights."""

import argparse
import os
from pathlib import Path

import torch
import warp as wp
from rigid_data.core import FR3, HARP, read_core
from rigid_data.private import maximal_assets, reduced_assets
from rigid_data.readers import CoreReader, HarpWindow
from rigid_data.recipe import load_epoch, training_epoch


def reduced_loss(batch, network, device, checkpoint):
    if isinstance(batch, HarpWindow):
        rows = batch.frame(0)
        opt = rows.bind(batch.episode, checkpoint, weights=network)
        warm = rows.inputs["warm"]
        cost, _, _ = rows.evaluate(warm)
        smooth, _, _ = rows.evaluate(rows.acc_smooth)
        a = torch.where((cost < smooth)[:, None], warm, rows.acc_smooth)
        _, g, _ = rows.evaluate(a)
        direction, logs = opt(g.float())
        new_cost, _, _ = rows.evaluate(a + direction * logs.exp().index_select(1, opt.scale_groups))
        return new_cost.sum()

    p = batch.shadow
    index = torch.zeros(len(batch.world), device=str(device), dtype=torch.long)
    batch.load(index, torch.ones_like(index, dtype=torch.bool))
    g, _ = p._objective()
    direction, logs = p.optimizer(g.detach())
    step = direction * logs.exp().index_select(1, p.optimizer.scale_groups)
    # First-order derivative of the native cost at the proposed acceleration.
    with torch.no_grad():
        p._acceleration.add_(step)
        grad, cost = p._objective()
        if not torch.isfinite(cost).all():
            raise ValueError("Nonfinite native objective")
    return (grad.detach() * step).sum()


def check(args, device):
    if args.solver == "reduced":
        from joint_optimizer import SharedJointOptimizer  # noqa: PLC0415

        network = SharedJointOptimizer(
            [("free",)],
            args.checkpoint,
            width=128,
            mlp_width=192,
            absolute_scale=True,
            previous_scale=True,
            scale_by="embodiment",
            acceleration_scale=True,
        ).weights.to(str(device))
        if not args.corpus:
            sample = reduced_assets(
                args.bank, network, device, worlds=2, seed=1, rank=0, workers=1, names=["example_cartpole", "hammer"]
            )
    else:
        from leco._src.nn.network import LearnedOptimizer  # noqa: PLC0415

        network = LearnedOptimizer(
            width=192, vector_size=6, use_pin_feature=False, rigid_baseline=True, history_window=3, scale_split=True
        ).to(str(device))
        if not args.corpus:
            sample = maximal_assets(
                args.bank, network, device, worlds=2, seed=1, names=["robot_cartpole_0"], horizons=[12]
            )

    reader = CoreReader(args.root, args.solver, network, device)
    source = f"{args.solver}/assets"
    if args.corpus:
        from rigid_data.corpus.bank import windows as corpus_windows  # noqa: PLC0415

        selected = [w for w in corpus_windows(args.root, first_train_only=True) if w.index < 2]
        tasks = {w.task for w in selected}
        private = {}
    else:
        private = {source: sample}
        windows = read_core(args.root)
        # Exercise even the flagged smooth-bar layout in the all-task diagnostic.
        selected = []
        tasks = (*FR3, *HARP) if args.all_tasks else ("handover", *HARP)
        for task in tasks:
            rows = [w for w in windows if w.task == task and w.split == "train"][:2]
            if len(rows) != 2:
                raise ValueError(f"Missing sample for {task}")
            selected.extend(rows)
    plan = training_epoch(
        selected,
        solver=args.solver,
        batch_size=2,
        seed=10,
        include_flagged=args.all_tasks,
        private_batches=dict.fromkeys(private, 2),
    )
    if len(plan) != len(tasks) + 2 * len(private):
        raise ValueError("Unexpected diagnostic batch count")
    for request, batch in load_epoch(plan, solver=args.solver, core=reader, private=private):
        network.zero_grad(set_to_none=True)
        if args.solver == "reduced":
            loss = reduced_loss(batch, network, device, args.checkpoint)
        else:
            after, valid = batch.iterate()
            if not valid.all():
                raise ValueError("Invalid maximal iteration")
            loss = after.sum()
        loss.backward()
        grads = [p.grad for p in network.parameters() if p.grad is not None]
        if not torch.isfinite(loss) or not grads or not all(torch.isfinite(g).all() for g in grads):
            raise ValueError(f"Bad backward pass for {request}")
        print("PASS", args.solver, request.windows[0].task if request.windows else request.source, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=("reduced", "maximal"))
    parser.add_argument("root", type=Path)
    parser.add_argument("bank", type=Path, nargs="?")
    parser.add_argument(
        "--corpus", action="store_true", help="Check the first training layout of each generated corpus task"
    )
    parser.add_argument("--all-tasks", action="store_true", help="Include every layout, even flagged examples")
    parser.add_argument("--checkpoint", default=os.environ.get("G2_CHECKPOINT"))
    args = parser.parse_args()
    if not args.corpus and args.bank is None:
        parser.error("bank is required without --corpus")
    wp.init()
    torch.manual_seed(1228)
    dev = wp.get_device("cuda:0")
    with wp.ScopedDevice(dev), torch.cuda.stream(wp.stream_to_torch(wp.get_stream(dev))):
        check(args, dev)
