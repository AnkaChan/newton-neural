"""Run standalone training and log each rank's progress and checkpoints."""

import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from ..config import resolve_device
from ..data.io import read_checkpoint, save_checkpoint
from ..nn.network import LearnedOptimizer
from .batch import TrainingBatch
from .pool import EpisodePool
from .schedule import contact_scale, learning_rate


def build_optimizers(network, config):
    rate = learning_rate(config, 0)
    matrix, other = [], []
    output_ids = {
        id(p)
        for head in (network.direction_head, network.scale_head)
        if head is not None
        for p in head[-1].parameters()
    }
    for parameter in network.parameters():
        use_muon = config.optimizer == "muon" and parameter.ndim == 2 and id(parameter) not in output_ids
        (matrix if use_muon else other).append(parameter)
    optimizers = {"adamw": torch.optim.AdamW(other, lr=rate, weight_decay=config.weight_decay, fused=True)}
    if matrix:
        optimizers["muon"] = torch.optim.Muon(
            matrix, lr=rate, weight_decay=config.weight_decay, adjust_lr_fn="match_rms_adamw"
        )
    return optimizers


def train(config, output, *, resume=None, steps=None, placement=None):
    device = resolve_device()
    total_steps = config.train.steps if steps is None else steps
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("training steps must be a positive integer")
    torch.manual_seed(config.seed)
    rank = placement.rank if placement else 0
    generator = torch.Generator().manual_seed(config.seed + 104729 * rank)
    distributed = placement is not None and len(placement.layout) > 1
    network = LearnedOptimizer(**asdict(config.network)).to(device).train()
    optimizers = build_optimizers(network, config.train)
    start, saved = 0, None
    checkpoint = read_checkpoint(resume) if resume is not None else None
    if checkpoint is not None:
        expected = (rank, placement.layout) if placement else None
        if checkpoint.get("placement") != expected:
            raise ValueError("Resume requires the original rank and world layout")
        old, new = dict(checkpoint["config"]), config.to_dict()
        # Legacy checkpoints predate the optional SOMA fields.
        old["data"].setdefault("soma_root", None)
        old["train"].setdefault("timestep_range", None)
        for values in (old, new):
            values.pop("device", None)
            values["train"] = {
                key: value for key, value in values["train"].items() if key not in {"steps", "learning_rate_schedule"}
            }
        if old != new:
            raise ValueError("resume only allows changes to steps and learning_rate_schedule")
        network.load_state_dict(checkpoint["network"])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(checkpoint["optimizers"][name])
        start, saved = checkpoint["step"], checkpoint["pool"]
        generator.set_state(checkpoint["sampler_rng"])
    elif config.train.initial_checkpoint is not None:
        initial = read_checkpoint(config.train.initial_checkpoint)
        if initial["config"]["network"] != asdict(config.network):
            raise ValueError("initial checkpoint must use the configured network architecture")
        network.load_state_dict(initial["network"])
    if start >= total_steps:
        raise ValueError("requested total steps must exceed the checkpoint step")
    if placement:
        placement.start(network, start, total_steps)
    if "muon" in optimizers:
        optimizer = optimizers["muon"]
        # A tensor learning rate changes without recompiling the optimizer.
        for group in optimizer.param_groups:
            group["lr"] = torch.tensor(float(group["lr"]), device=device)
        optimizer.step = torch.compile(optimizer.step, mode="reduce-overhead", fullgraph=True)
    network.compile(dynamic=True)
    pool = EpisodePool(config, network, device, generator, saved=saved, step=start)
    batch = TrainingBatch(network)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    print(  # noqa: T201
        json.dumps(
            {
                "event": "start",
                "self_contact_dat": config.solver.dat,
                "dat_mode": config.solver.dat_mode if config.solver.dat else None,
                "collision_detection": config.solver.collision_detection,
                "device": str(device),
                "sequences": len(pool.dataset),
                "parameters": sum(p.numel() for p in network.parameters()),
                "step": start,
            }
        ),
        flush=True,
    )
    if placement:
        placement.monitor.sample(start)
    for step in range(start + 1, total_steps + 1):
        torch.compiler.cudagraph_mark_step_begin()
        log_step = step == 1 or step % config.train.log_every == 0 or step == total_steps
        scale = contact_scale(config, step)
        rate = learning_rate(config.train, step)
        for optimizer in optimizers.values():
            for group in optimizer.param_groups:
                if isinstance(group["lr"], torch.Tensor):
                    group["lr"].fill_(rate)
                else:
                    group["lr"] = rate
        network.zero_grad(set_to_none=True)
        selected = torch.randperm(len(pool.episodes), generator=generator)[
            : config.train.sequence_mean_samples
        ].tolist()
        static_samples = sum(pool.episodes[i].sequence.metadata.get("static_body", False) for i in selected)
        completed = batch.iterate(
            pool.episodes,
            selected,
            body_stiffness=config.physics.body_contact_stiffness * scale,
            cloth_stiffness=config.physics.cloth_contact_stiffness * scale,
        )
        completed = pool.screen_completed(completed, selected_count=len(selected))
        with pool.batch_preparation():
            accepted = {index for index, _ in completed}
            for index in selected:
                if index not in accepted:
                    pool.reset(index, step)
            losses = [result.after.detach() for _, result in completed] if log_step else []
            if completed:
                torch.stack([result.after for _, result in completed]).sum().backward()
            if distributed:
                finite, update = placement.reduce(network, bool(completed))
            else:
                gradients = [p.grad for p in network.parameters() if p.grad is not None]
                finite = not gradients or bool(
                    torch.stack(torch._foreach_norm(gradients, float("inf"))).isfinite().all()
                )
                update = completed and finite
                if update:
                    # Rejected samples contribute zero to the mean.
                    torch._foreach_div_(gradients, len(selected))
            if update:
                for optimizer in optimizers.values():
                    optimizer.step()
                if completed:
                    pool.accept_many(completed, step)
            elif not finite:
                for index, _ in completed:
                    pool.reset(index, step)
        if placement and (log_step or step == start + 1 or (placement.monitor.trial and step == 10)):
            placement.monitor.sample(step)
        if log_step:
            losses = torch.stack(losses).cpu().tolist() if losses else []
            record = {
                "step": step,
                "loss": sum(losses) / len(losses) if losses else None,
                "accepted": len(completed) if finite else 0,
                "learning_rate": rate,
                "contact_scale": scale,
                "resets": pool.resets,
                "seconds": time.monotonic() - started,
            }
            if pool.quality:
                record["data_quality"] = dict(pool.quality)
            if config.train.static_body_probability or config.train.static_body_slots:
                record["static_samples"] = static_samples
                record["static"] = [
                    {
                        "slot": index,
                        "frame": e.state.frame,
                        "garment": e.sequence.metadata.get("garment"),
                        "speed_rms": float(e.state.velocity.square().sum(-1).mean().sqrt()),
                        "scale": e.state.history.log_scale.exp().squeeze().tolist(),
                    }
                    for index, e in enumerate(pool.episodes)
                    if e.sequence.metadata.get("static_body", False)
                ]
            print(json.dumps(record), flush=True)  # noqa: T201
            with (output / "train.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
        if step % config.train.save_every == 0 or step == total_steps:
            payload = {
                "config": config.to_dict(),
                "step": step,
                "network": network.state_dict(),
                "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
                "pool": pool.checkpoint(),
                "sampler_rng": generator.get_state(),
                "contact_scale": scale,
            }
            if placement:
                payload["placement"] = (rank, placement.layout)
            save_checkpoint(output / "checkpoint.pt", payload)
            save_checkpoint(
                output / f"weights_{step:06d}.pt",
                {name: payload[name] for name in ("config", "step", "network", "contact_scale")},
            )
    return output / "checkpoint.pt"
