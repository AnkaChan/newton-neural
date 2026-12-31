"""Baseline rollouts on the new deformable data set (configs/deformable_v2.yaml).

The shipped weight (grad_h3_logmag, step 1000000) runs the episodes of the new recipe in
the training loop, with no optimizer step. For every physical step the script stores the end
state and the implicit Euler residual: the gradient of the step objective at the accepted
state. This is the baseline that later variants are compared with.

Output: ``raw/v2/<name>/episode_<id>.npz`` and ``raw/v2/<name>/index.json``.

Needs one visible GPU: ``CUDA_VISIBLE_DEVICES=0 python rollout_v2.py --name unit --unit-share 1``.
"""

import argparse
from dataclasses import asdict, replace
import json
import time
from pathlib import Path

import numpy as np
import torch

from leco._src.config import resolve_device
from leco._src.nn.network import LearnedOptimizer
from leco._src.solver.energy import TERM_NAMES, sum_gradients
from leco._src.training.batch import TrainingBatch
from leco._src.training.pool import EpisodePool
from leco._src.training.schedule import contact_scale
if __package__:
    from . import rigid_dat
    from .common import REVIEW, SHIPPED_WEIGHT, TRAINING, load_training_config, network_state
    from .intersections import count_intersections
    from .rollout_health import screen, summarize
else:
    import rigid_dat
    from common import REVIEW, SHIPPED_WEIGHT, TRAINING, load_training_config, network_state
    from intersections import count_intersections
    from rollout_health import screen, summarize


def gradient_norms(gradient, pinned):
    """Return L2 norms over all free coordinates and over all coordinates, including reactions."""
    squared = gradient.double().square().sum(dim=-1)
    return torch.stack((squared.masked_fill(pinned, 0).sum(), squared.sum())).sqrt()


def residual_ratios(initial, final):
    """Keep the two measured norms. A zero denominator has no defined ratio."""
    result = {}
    for suffix, (before, after) in zip(("", "_all"), torch.stack((initial, final), dim=1).tolist(), strict=True):
        result["grad_l2_initial" + suffix] = before
        result["grad_l2_final" + suffix] = after
        result["r_rel" + suffix] = after / before if before else None
    return result


def packaged_defaults(weights):
    """Use the packaged network recipe without changing the v2 scene distribution."""
    if Path(weights).resolve() != SHIPPED_WEIGHT.resolve():
        return None, 500000
    saved = torch.load(weights, map_location="cpu", weights_only=False)
    metadata = saved["manifest"]["metadata"]
    if metadata["source"] != "grad_h3_logmag":
        raise ValueError("Update the packaged v2 network recipe for this checkpoint")
    return str(TRAINING / "configs" / "grad_h3_logmag_1m.yaml"), metadata["training_step"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(TRAINING / "configs" / "deformable_v2.yaml"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--unit-share", type=float, default=None, help="override data.unit_test_probability")
    parser.add_argument("--episodes", type=int, default=60, help="episodes to store")
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--slots", type=int, default=12)
    parser.add_argument("--keep-states", type=int, default=10 ** 9, help="episodes whose vertex states are stored")
    parser.add_argument("--keep-ids", default=None, help="comma list: store the vertex states of these episodes only")
    parser.add_argument("--max-iterations", type=int, default=400000)
    parser.add_argument("--training-step", type=int)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--r-rel", action="store_true", help="record ||grad E(x_K)|| / ||grad E(x_0)|| per frame")
    parser.add_argument("--weights", default=str(SHIPPED_WEIGHT), help="the weight file to evaluate (default: the shipped weight)")
    parser.add_argument("--self-contact-dat", action="store_true",
                        help="DAT for the pairs inside the deformable surface (cloth and solids), all scenes. "
                             "Pinned vertices are not truncated")
    parser.add_argument("--rigid-deformable-dat", action="store_true",
                        help="DAT for the pairs between the deformable surface and the rigid parts (grippers, "
                             "colliders, ground). Unit-test scenes only: not for the human body")
    parser.add_argument("--network-config", default=None,
                        help="training config of that weight; only its network section is used.")
    parser.add_argument("--intersection-stride", type=int, default=10,
                        help="Check triangles every N steps and on the last step. Zero disables sampling.")
    args = parser.parse_args()
    if args.intersection_stride < 0:
        parser.error("intersection stride must be nonnegative")

    default_network, default_step = packaged_defaults(args.weights)
    args.network_config = args.network_config or default_network
    if args.training_step is None:
        args.training_step = default_step
    config, _ = load_training_config(args.config)
    if args.unit_share is not None:
        config = replace(config, data=replace(config.data, unit_test_probability=args.unit_share))
    # Every episode runs the longest horizon; all slots advance in each iteration.
    config = replace(config, train=replace(
        config.train, environment_slots=args.slots, sequence_mean_samples=args.slots,
        episode_horizons=[args.horizon], episode_horizon_slot_caps={args.horizon: args.slots}, horizon_unlock_steps=0))
    if args.network_config:                                                # the network of the weight, the data of --config
        from leco._src.config import load_config
        config = replace(config, network=load_config(args.network_config).network)
    if args.self_contact_dat:                                              # the DAT settings of the inference examples
        config = replace(config, solver=replace(config.solver, dat=True, dat_mode="incremental",
                                                collision_detection="dynamic"))
    device = resolve_device()
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    network = LearnedOptimizer(**asdict(config.network)).to(device).train()
    network.load_state_dict(network_state(args.weights))
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    step0 = args.training_step
    scale = contact_scale(config, step0)
    body_k = config.physics.body_contact_stiffness * scale
    cloth_k = config.physics.cloth_contact_stiffness * scale
    radius = config.physics.body_contact_radius

    keep_ids = None if args.keep_ids is None else {int(k) for k in args.keep_ids.split(",")}
    out = REVIEW / "raw" / "v2" / args.name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("episode_*.npz"):
        old.unlink()

    count = {"episodes": 0}
    live, saved = {}, {}
    reason = {"value": "bad_edges"}

    def cpu(tensor):
        return tensor.detach().cpu().numpy().astype(np.float32)

    def register(slot, episode):
        sequence, model = episode.sequence, episode.solver.model
        physics = model.config
        if args.rigid_deformable_dat:
            rigid_dat.attach(episode, self_contact=config.solver.dat)
        meta = {k: v for k, v in sequence.metadata.items() if k not in ("body_betas",)}
        length = float(model.rest_edge_length.mean())
        if len(sequence.faces):                                            # the cloth triangles only, as in the pool
            faces = sequence.faces
            pairs = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
            length = float((sequence.rest[pairs[:, 0]] - sequence.rest[pairs[:, 1]]).norm(dim=-1).mean())
            number = model.material.tri_ke * sequence.dt ** 2 / (model.material.density * length ** 2)
        else:                                                              # solids only: the number of the first solid
            number = meta["solids"][0]["S"]
        live[slot] = {
            "meta": {
                "id": count["episodes"], "source": sequence.source, "name": sequence.name, "horizon": int(sequence.num_steps),
                "dt": float(sequence.dt), "iterations": int(episode.solver.config.iterations), "vertices": len(model.rest),
                "pinned": int(sequence.pin_mask.sum()),
                "material": asdict(model.material),
                "cloth_friction": physics.cloth_friction_coefficient,
                "mean_edge": length, "S": number, "cloth_vertices": int(meta.get("cloth_vertices", len(model.rest))),
                "scene": meta, "steps": [],
            },
            "cloth": [cpu(episode.state.positions)], "body": [cpu(episode.control.body_current)],
            # The contact surface: the cloth triangles, then the boundary triangles of the solids.
            "faces": model.faces.detach().cpu().numpy().astype(np.int32), "body_faces": sequence.body_faces.numpy().astype(np.int32),
            "edges": model.edges.detach().cpu().numpy().astype(np.int32), "rest_edge_length": cpu(model.rest_edge_length),
        }
        count["episodes"] += 1

    def finish(slot, completed):
        item = live.pop(slot)
        meta = item["meta"]
        meta["end"] = "completed" if completed else reason["value"]
        meta["steps_done"] = len(item["cloth"]) - 1
        meta["legacy_end"] = meta["end"]
        meta["end"] = screen(meta)
        if meta["id"] >= args.episodes:                                     # only the first scenes drawn count
            return
        if (meta["id"] in keep_ids) if keep_ids is not None else (meta["id"] < args.keep_states):
            np.savez_compressed(out / f"episode_{meta['id']}.npz", cloth=np.stack(item["cloth"]), body=np.stack(item["body"]),
                                faces=item["faces"], body_faces=item["body_faces"], edges=item["edges"],
                                rest_edge_length=item["rest_edge_length"])
        saved[meta["id"]] = meta

    original_reset = EpisodePool.reset

    def reset(self, index, step):
        episode = self.episodes[index]
        if index in live:
            finish(index, episode.state.frame == episode.sequence.num_steps)
        original_reset(self, index, step)
        register(index, self.episodes[index])

    EpisodePool.reset = reset

    started = time.monotonic()
    pool = EpisodePool(config, network, device, generator, step=step0)
    for slot, episode in enumerate(pool.episodes):
        register(slot, episode)
    batch = (rigid_dat.RigidDATBatch if args.rigid_deformable_dat else TrainingBatch)(network)
    rigid_dat.prepare(pool.episodes)
    names = {name: TERM_NAMES.index(name) for name in ("body_contact", "body_friction", "cloth_contact", "cloth_friction")}

    iteration = 0
    with torch.no_grad():
        while iteration < args.max_iterations and len(saved) < args.episodes:
            iteration += 1
            torch.compiler.cudagraph_mark_step_begin()
            selected = list(range(len(pool.episodes)))
            completed = batch.iterate(pool.episodes, selected, body_stiffness=body_k, cloth_stiffness=cloth_k)
            accepted = {index for index, _ in completed}
            for index, result in completed:
                episode = pool.episodes[index]
                if args.r_rel and episode.state.iteration == 0:
                    # iterate returns a proposal. The pool still holds x_0 until accept_many below.
                    state, solver = episode.state, episode.solver
                    initial = solver.energy.gradient(
                        state.candidate.detach().contiguous(), state.inertial, state.positions, state.body_contact,
                        cloth_pairs=state.collision_snapshot.contacts,
                        cloth_stiffness=cloth_k if episode.cloth_contact else 0., body_stiffness=body_k,
                        external_forces=episode.control.external_forces)
                    live[index]["initial_norms"] = gradient_norms(initial, solver.model.pinned)
                if episode.state.iteration + 1 != episode.solver.config.iterations:
                    continue
                # The last iteration of a physical step: measure the accepted end state.
                state, solver, model = episode.state, episode.solver, episode.solver.model
                x = result.positions.detach().contiguous()
                values, gradients = solver.energy._evaluate(
                    x, state.inertial, state.positions, state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
                    cloth_stiffness=cloth_k if episode.cloth_contact else 0., body_stiffness=body_k)
                gradient = sum_gradients(gradients, episode.control.external_forces)
                residual = gradient.norm(dim=-1)
                extra = {}
                if args.r_rel:
                    final = gradient_norms(gradient, model.pinned)
                    extra = residual_ratios(live[index].pop("initial_norms"), final)
                # In edge lengths: the move that the residual force would give a free vertex in one step.
                relative = residual * solver.timestep ** 2 / (model.vertex_mass * model.rest_edge_length.mean())
                force = gradients.norm(dim=-1)
                # With the rigid-deformable DAT the rigid parts are where DAT let them go.
                joint = getattr(episode, "rigid_dat", None) is not None
                body = episode.body if joint else episode.control.body_next
                contact = solver.body_query.query(x, body, episode.frame_body if joint else episode.control.body_current)
                ratio = model.edge_ratios(x)
                pins = episode.control.pin_targets
                pin_error = float((x[solver.pin_indices] - pins).norm(dim=-1).max()) if solver.has_pins else 0.0
                hits = {}
                frame = state.frame + 1
                if args.intersection_stride and (frame % args.intersection_stride == 0
                                                 or frame == episode.sequence.num_steps):
                    self_hits, body_hits = count_intersections(x, model.faces, body, episode.sequence.body_faces)
                    hits = {"self_intersections": self_hits, "body_intersections": body_hits}
                live[index]["meta"]["steps"].append({
                    **hits, **extra,
                    "speed_max": float((x - state.positions).norm(dim=-1).max() / solver.timestep),
                    "pin_error_max": pin_error,
                    "residual_rms": float(residual.square().mean().sqrt()),
                    "relative_p50": float(relative.median()), "relative_p95": float(relative.quantile(0.95)),
                    "relative_rms": float(relative.square().mean().sqrt()),
                    "clear_min": float(contact.clearance.min()),
                    "inside": float((contact.clearance < 0).float().mean()),
                    "ratio_max": float(ratio.max()), "ratio_p99": float(ratio.quantile(0.99)), "ratio_min": float(ratio.min()),
                    **{name: float((force[row] > 0).float().mean()) for name, row in names.items()},
                    "body_force_sum": float(force[names["body_contact"]].sum()),
                    "body_friction_sum": float(force[names["body_friction"]].sum()),
                    "weight": float(model.vertex_mass.sum() * config.physics.gravity),
                    # How far the rigid parts are behind their prescribed pose [m].
                    "body_lag": float((body - episode.control.body_next).norm(dim=-1).max()),
                })
                live[index]["cloth"].append(cpu(x))
                live[index]["body"].append(cpu(body))
            with pool.batch_preparation():
                reason["value"] = "rejected_nonfinite"
                for index in selected:
                    if index not in accepted:
                        pool.reset(index, step0)
                reason["value"] = "bad_edges"
                pool.accept_many(completed, step0)
            rigid_dat.prepare(pool.episodes)
            if iteration % 1000 == 0:
                print(json.dumps({"iteration": iteration, "started": count["episodes"], "stored": len(saved),
                                  "seconds": round(time.monotonic() - started, 1)}), flush=True)

    index = {"config": args.config, "weights": args.weights, "network_config": args.network_config,
             "self_contact_dat": config.solver.dat, "rigid_deformable_dat": args.rigid_deformable_dat,
             "dat_mode": config.solver.dat_mode if config.solver.dat else None,
             "collision_detection": config.solver.collision_detection,
             "unit_share": config.data.unit_test_probability, "iterations": iteration,
             "training_step": step0, "seed": args.seed, "contact_scale": scale, "contact_radius": radius,
             "intersection_stride": args.intersection_stride,
             "health": summarize(saved.values()), "episodes": {str(i): saved[i] for i in sorted(saved)}}
    (out / "index.json").write_text(json.dumps(index, indent=1))
    ends = {}
    for meta in saved.values():
        ends[meta["end"]] = ends.get(meta["end"], 0) + 1
    print(json.dumps({"event": "done", "iterations": iteration, "stored": len(saved), "ends": ends,
                      "health": index["health"],
                      "seconds": round(time.monotonic() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
