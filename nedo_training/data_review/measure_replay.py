"""Replay the training loop with the shipped weight frozen and record what the episodes contain.

The training of the deformable weight stores no trajectories. Every training state comes
from an episode that the network itself rolls out: ``EpisodePool`` samples a garment, a body
shape, a motion window, a material and an iteration budget, and ``TrainingBatch`` advances
the episodes one network iteration at a time. This script runs that same loop with the
values of the end of training (step 500000: contact scale 1, all horizons unlocked) and the
final weight, takes no optimizer step, and records each episode and each physical step.

Output: ``raw/replay.npz`` (per-episode and per-step columns, pooled histograms) and
``raw/examples.npz`` (states for the figures). ``aggregate.py`` turns them into site data.

Needs one visible GPU: ``CUDA_VISIBLE_DEVICES=0 python measure_replay.py --iterations 40000``.
"""

import argparse
from dataclasses import asdict
import json
import time

import numpy as np
import torch

from common import REVIEW, SHIPPED_WEIGHT, load_training_config, network_state
from leco._src.config import resolve_device
from leco._src.nn.network import LearnedOptimizer
from leco._src.solver.energy import TERM_NAMES, sum_gradients
from leco._src.training.batch import TrainingBatch
from leco._src.training.pool import EpisodePool
from leco._src.training.schedule import contact_scale, horizons

RATIO_EDGES = np.logspace(np.log10(0.25), np.log10(8.0), 81)        # edge length / rest length
CLEAR_EDGES = np.linspace(-0.02, 0.06, 161)                          # signed distance to the body [m]
FORCE_EDGES = np.logspace(-7, 2, 91)                                 # contact force on a vertex [N]
SPEED_EDGES = np.logspace(-3, 1.5, 91)                               # vertex speed [m/s]


class Histogram:
    def __init__(self, edges, device):
        self.edges = torch.as_tensor(edges, dtype=torch.float32, device=device)
        self.counts = torch.zeros(len(edges) + 1, dtype=torch.int64, device=device)

    def add(self, values):
        self.counts += torch.bincount(torch.bucketize(values.flatten().float(), self.edges), minlength=len(self.counts))

    def numpy(self):
        return self.counts.cpu().numpy()


def quantiles(values, points):
    values = values.flatten().float()
    return torch.quantile(values, torch.tensor(points, device=values.device, dtype=values.dtype)).tolist()


def ratio_stats(model, positions, prefix):
    ratios = model.edge_ratios(positions)
    p1, p50, p99 = quantiles(ratios, (0.01, 0.5, 0.99))
    return ratios, {
        f"{prefix}_p1": p1, f"{prefix}_p50": p50, f"{prefix}_p99": p99,
        f"{prefix}_min": float(ratios.min()), f"{prefix}_max": float(ratios.max()),
        f"{prefix}_frac_gt_1p1": float((ratios > 1.1).float().mean()),
        f"{prefix}_frac_gt_1p5": float((ratios > 1.5).float().mean()),
        f"{prefix}_frac_gt_4": float((ratios > 4.0).float().mean()),
        f"{prefix}_frac_lt_0p9": float((ratios < 0.9).float().mean()),
    }


def clearance_stats(clearance, radius, prefix):
    return {
        f"{prefix}_min": float(clearance.min()),
        f"{prefix}_frac_lt_radius": float((clearance < radius).float().mean()),
        f"{prefix}_frac_lt_0": float((clearance < 0).float().mean()),
        f"{prefix}_frac_lt_m5mm": float((clearance < -0.005).float().mean()),
        f"{prefix}_frac_lt_1cm": float((clearance < 0.01).float().mean()),
    }


def snapshot(episode, positions, clearance=None, body=None, extra=None):
    """A CPU copy of one state for the figures."""
    sequence = episode.sequence
    state = {
        "positions": positions.detach().cpu().numpy().astype(np.float32),
        "faces": sequence.faces.numpy().astype(np.int32),
        "body": (episode.control.body_next if body is None else body).detach().cpu().numpy().astype(np.float32),
        "body_faces": sequence.body_faces.numpy().astype(np.int32),
        "rest_edge_ratio": episode.solver.model.edge_ratios(positions).detach().cpu().numpy().astype(np.float32),
        "edges": episode.solver.model.edges.detach().cpu().numpy().astype(np.int32),
        "meta": json.dumps({"garment": sequence.metadata.get("garment"), "motion": sequence.name,
                            "frame": int(episode.state.frame), "num_steps": int(sequence.num_steps),
                            "material": asdict(episode.solver.model.material), **(extra or {})}),
    }
    if clearance is not None:
        state["clearance"] = clearance.detach().cpu().numpy().astype(np.float32)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=40000, help="network iterations of the training loop")
    parser.add_argument("--training-step", type=int, default=500000, help="the training step whose schedule is replayed")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--tag", default="replay")
    args = parser.parse_args()

    config, _ = load_training_config()
    device = resolve_device()
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    network = LearnedOptimizer(**asdict(config.network)).to(device).train()
    network.load_state_dict(network_state())
    for parameter in network.parameters():
        parameter.requires_grad_(False)

    step0 = args.training_step
    scale = contact_scale(config, step0)
    body_k = config.physics.body_contact_stiffness * scale
    cloth_k = config.physics.cloth_contact_stiffness * scale
    radius = config.physics.body_contact_radius

    episodes, steps = [], []
    current = {}      # slot -> episode record
    examples = {}
    garments_seen = set()
    extremes = {"stretch": (-1.0, None), "penetration": (1.0, None), "self_contact": (-1.0, None)}
    hist = {name: Histogram(edges, device) for name, edges in (
        ("ratio_start", RATIO_EDGES), ("ratio_step", RATIO_EDGES),
        ("clear_start", CLEAR_EDGES), ("clear_step", CLEAR_EDGES),
        ("body_force", FORCE_EDGES), ("cloth_force", FORCE_EDGES), ("speed", SPEED_EDGES))}

    pool_box = {}

    def register(slot, episode):
        sequence, model = episode.sequence, episode.solver.model
        ratios, start = ratio_stats(model, episode.state.positions, "start_ratio")
        hist["ratio_start"].add(ratios)
        contact = episode.solver.body_query.query(episode.state.positions, episode.control.body_current,
                                                  episode.control.body_current)
        hist["clear_start"].add(contact.clearance)
        record = {
            "id": len(episodes), "slot": slot, "garment": sequence.metadata["garment"],
            "motion": sequence.metadata["motion"].rsplit("/", 1)[-1].removesuffix(".npz"),
            "start_frame": int(sequence.metadata["start_frame"]), "gender": sequence.metadata["body_gender"],
            "betas": sequence.metadata["body_betas"], "horizon": int(sequence.num_steps), "dt": float(sequence.dt),
            "iterations": int(episode.solver.config.iterations), "cloth_contact": bool(episode.cloth_contact),
            "vertices": len(model.rest), "pinned": int(model.pinned.sum()),
            "mean_edge": float(model.rest_edge_length.mean()), "mass": float(model.vertex_mass.sum()),
            **{f"mat_{k}": v for k, v in asdict(model.material).items()},
            **start, **clearance_stats(contact.clearance, radius, "start_clear"),
            "steps_done": 0, "end": "running",
        }
        episodes.append(record)
        current[slot] = record
        garment = record["garment"]
        if garment not in garments_seen:
            garments_seen.add(garment)
            examples[f"start::{garment}"] = snapshot(episode, episode.state.positions, contact.clearance,
                                                     body=episode.control.body_current)
            record["example"] = True

    reason = {"value": "bad_edges"}
    original_reset = EpisodePool.reset

    def reset(self, index, step):
        episode = self.episodes[index]
        record = current.get(index)
        if record is not None:
            record["end"] = ("completed" if episode.state.frame == episode.sequence.num_steps else reason["value"])
            if record.get("example") and record["end"] != "completed":
                record["example"] = False
        original_reset(self, index, step)
        register(index, self.episodes[index])

    EpisodePool.reset = reset

    started = time.monotonic()
    pool = EpisodePool(config, network, device, generator, step=step0)
    pool_box["pool"] = pool
    for slot, episode in enumerate(pool.episodes):
        register(slot, episode)
    batch = TrainingBatch(network)
    print(json.dumps({"event": "start", "contact_scale": scale, "horizons": horizons(config.train, step0),
                      "iterations": args.iterations}), flush=True)

    rejected = 0
    with torch.no_grad():
        for iteration in range(1, args.iterations + 1):
            torch.compiler.cudagraph_mark_step_begin()
            selected = torch.randperm(len(pool.episodes), generator=generator)[:config.train.sequence_mean_samples].tolist()
            completed = batch.iterate(pool.episodes, selected, body_stiffness=body_k, cloth_stiffness=cloth_k)
            accepted = {index for index, _ in completed}
            for index, result in completed:
                episode = pool.episodes[index]
                if episode.state.iteration + 1 != episode.solver.config.iterations:
                    continue
                # The last iteration of a physical step: measure the accepted end state.
                state, solver, model = episode.state, episode.solver, episode.solver.model
                x = result.positions.detach().contiguous()
                pairs = state.collision_snapshot.contacts
                values, gradients = solver.energy._evaluate(
                    x, state.inertial, state.positions, state.body_contact, cloth_pairs=pairs,
                    cloth_stiffness=cloth_k if episode.cloth_contact else 0., body_stiffness=body_k)
                force = gradients.norm(dim=-1)                      # [terms, vertices], N
                free = ~model.pinned
                total = sum_gradients(gradients)
                body_f, body_fr, cloth_f, cloth_fr = (force[TERM_NAMES.index(n)] for n in
                                                     ("body_contact", "body_friction", "cloth_contact", "cloth_friction"))
                contact = solver.body_query.query(x, episode.control.body_next, episode.control.body_current)
                ratios, stretch = ratio_stats(model, x, "ratio")
                speed = (x - state.positions).norm(dim=-1) / solver.timestep
                body_speed = (episode.control.body_next - episode.control.body_current).norm(dim=-1) / solver.timestep
                hist["ratio_step"].add(ratios)
                hist["clear_step"].add(contact.clearance)
                hist["body_force"].add(body_f[body_f > 0])
                hist["cloth_force"].add(cloth_f[cloth_f > 0])
                hist["speed"].add(speed)
                record = current[index]
                row = {
                    "episode": record["id"], "frame": int(state.frame),
                    **{f"E_{name}": float(v) for name, v in zip(TERM_NAMES, values)},
                    "body_active_frac": float((body_f > 0).float().mean()),
                    "body_force_max": float(body_f.max()), "body_force_sum": float(body_f.sum()),
                    "body_friction_active_frac": float((body_fr > 0).float().mean()),
                    "body_friction_max": float(body_fr.max()),
                    # Friction over normal force on the vertices in body contact (1 means the Coulomb limit).
                    "body_friction_ratio_p50": float((body_fr / (record["mat_friction_coefficient"] * body_f))[body_f > 0].median())
                    if bool((body_f > 0).any()) else float("nan"),
                    "cloth_active_frac": float((cloth_f > 0).float().mean()),
                    "cloth_force_max": float(cloth_f.max()), "cloth_force_sum": float(cloth_f.sum()),
                    "cloth_friction_max": float(cloth_fr.max()),
                    "cloth_candidates_vt": int(len(pairs.vertex_ids)), "cloth_candidates_ee": int(len(pairs.first_edge_ids)),
                    **clearance_stats(contact.clearance, radius, "clear"),
                    **stretch,
                    "speed_rms": float(speed.square().mean().sqrt()), "speed_max": float(speed.max()),
                    "body_speed_max": float(body_speed.max()),
                    "residual_rms": float(total[free].square().sum(-1).mean().sqrt()),
                    "weight": float(model.vertex_mass.sum() * config.physics.gravity),
                }
                steps.append(row)
                record["steps_done"] += 1
                # States for the figures.
                if record.get("example") and record["steps_done"] == record["horizon"]:
                    examples[f"end::{record['garment']}"] = snapshot(episode, x, contact.clearance,
                                                                     extra={"episode": record["id"]})
                for name, value, better in (("stretch", row["ratio_p99"], row["ratio_p99"] > extremes["stretch"][0]),
                                            ("penetration", row["clear_min"], row["clear_min"] < extremes["penetration"][0]),
                                            ("self_contact", row["cloth_active_frac"],
                                             row["cloth_active_frac"] > extremes["self_contact"][0])):
                    if better:
                        extremes[name] = (value, snapshot(episode, x, contact.clearance,
                                                          extra={"episode": record["id"], "value": value, "kind": name}))
            with pool.batch_preparation():
                reason["value"] = "rejected_nonfinite"
                for index in selected:
                    if index not in accepted:
                        rejected += 1
                        pool.reset(index, step0)
                reason["value"] = "bad_edges"
                pool.accept_many(completed, step0)
            if iteration % 2000 == 0 or iteration == args.iterations:
                print(json.dumps({"iteration": iteration, "episodes": len(episodes), "physical_steps": len(steps),
                                  "resets": pool.resets, "rejected": rejected,
                                  "seconds": round(time.monotonic() - started, 1)}), flush=True)

    for name, (_, state) in extremes.items():
        if state is not None:
            examples[f"extreme::{name}"] = state

    raw = REVIEW / "raw"
    raw.mkdir(exist_ok=True)
    arrays = {"meta": json.dumps({
        "iterations": args.iterations, "training_step": step0, "seed": args.seed, "contact_scale": scale,
        "body_contact_stiffness": body_k, "cloth_contact_stiffness": cloth_k,
        "horizons": horizons(config.train, step0), "resets": pool.resets, "rejected": rejected,
        "seconds": time.monotonic() - started, "weights": str(SHIPPED_WEIGHT),
        "samples_per_iteration": config.train.sequence_mean_samples, "slots": config.train.environment_slots})}
    arrays["episodes_json"] = json.dumps(episodes)
    keys = sorted(steps[0])
    for key in keys:
        arrays[f"step_{key}"] = np.asarray([row[key] for row in steps])
    for name, h in hist.items():
        arrays[f"hist_{name}"] = h.numpy()
    arrays.update(edges_ratio=RATIO_EDGES, edges_clear=CLEAR_EDGES, edges_force=FORCE_EDGES, edges_speed=SPEED_EDGES)
    np.savez_compressed(raw / f"{args.tag}.npz", **arrays)
    flat = {}
    for name, state in examples.items():
        for key, value in state.items():
            flat[f"{name}||{key}"] = value
    np.savez_compressed(raw / f"{args.tag}_examples.npz", **flat)
    print(json.dumps({"event": "done", "episodes": len(episodes), "physical_steps": len(steps),
                      "examples": len(examples)}), flush=True)


if __name__ == "__main__":
    main()
