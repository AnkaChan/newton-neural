"""Train the rigid LeCO: LeCO's training scheme on random chains of rigid bodies.

    python train_rigid.py --output runs/rigid_a --steps 40000
    python train_rigid.py --output runs/rigid_c --steps 80000 --joints all --floating 0.15 --drives 0.3 \
        --assets runs/dataset --asset-worlds 2048        # chains and Newton's own scenes and robots

With --assets, two pools of worlds train together: the random chains and the worlds of the dataset that
experiments/rigid/build_dataset.py makes from Newton's examples and robot files.
"""
import argparse
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import multigpu
multigpu.bind_gpu()

import numpy as np
import torch
import warp as wp

wp.config.quiet = True

from leco._src.nn.network import LearnedOptimizer
from leco._src.rigid.assets import AssetPool
from leco._src.rigid.scenes import HELD_OUT_JOINTS, TRAIN_JOINTS, Pool
from leco._src.training.runner import build_optimizers
from leco._src.training.schedule import learning_rate

NETWORK = dict(width=192, depth=1, initial_scale=1.0e-4, use_pin_feature=False, vector_size=6)
UNIT_FREE_SCALE = 2.0e-3        # start step scale of --unit-free, as a multiple of the body size of the world
HORIZONS = (1, 2, 4, 8, 16, 32, 64, 128)


def active_horizons(step, unlock, max_active=6):
    count = min(1 + step // unlock, len(HORIZONS))
    return HORIZONS[max(0, count - max_active):count]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--rigid-baseline", action="store_true", help="split force/torque RMS per object, learned steps per world")
    parser.add_argument("--initial-linear-scale", type=float, help="baseline initial translation step [m]")
    parser.add_argument("--scale-carry-ratio", type=float, default=1e6,
                        help="rigid baseline: bound the incoming scale relative to each channel's default")
    parser.add_argument("--initial-rotational-scale", type=float, default=1e-4, help="baseline initial angular step [rad]")
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--worlds", type=int, default=1024, help="worlds of random chains")
    parser.add_argument("--seed", type=int, default=317)
    parser.add_argument("--rate", type=float, default=1.0e-4)
    parser.add_argument("--contact-scale-start", type=float, default=1.0 / 300.0)
    parser.add_argument("--contact-ramp", type=float, default=0.2, help="share of the steps over which the contact stiffness ramps up")
    parser.add_argument("--k-lin", type=float, nargs=2, default=[3.0e3, 1.0e5], help="range of the joint spring on translations [N/m]")
    parser.add_argument("--k-ang", type=float, nargs=2, default=[30.0, 1.0e3], help="range of the joint spring on rotations [N m/rad]")
    parser.add_argument("--k-contact", type=float, nargs=2, default=[1.0e4, 1.0e5], help="range of the contact stiffness [N/m]")
    parser.add_argument("--authored-share", type=float, default=0., help="share of asset resets at the recorded VBD operating point when available")
    parser.add_argument("--asset-spread", type=float, default=3.0,
                        help="asset worlds: the stiffness rule times a factor in [1 / spread, spread]")
    parser.add_argument("--asset-limits", action="store_true",
                        help="asset worlds: keep the stiffness inside the ranges --k-lin, --k-ang, --k-contact")
    parser.add_argument("--damping", type=float, default=0.0, help="share of the resets with Newton VBD's joint and contact dampers")
    parser.add_argument("--damping-time", type=float, nargs=2, default=[1.0e-4, 0.2], help="range of the damping time kd / k [s]")
    parser.add_argument("--unit-free", action="store_true",
                        help="the design of the equivariance study: one step scale, rotation as an arc length at the radius of "
                             "gyration, start step scale as a multiple of the body size")
    parser.add_argument("--scales", type=int, choices=(1, 2, 6), default=1,
                        help="with --unit-free: step scales per world; 1: one for all six numbers, 2: translation and rotation, "
                             "6: one for each number in the body frame")
    parser.add_argument("--local-scale", action="store_true", help="step scales for each body (LeCO scale_mode per_node), not for each world")
    parser.add_argument("--lever", choices=("body", "world"), default="body",
                        help="with --unit-free: the length that turns a rotation into an arc; body: radius of gyration of each body, "
                             "world: the mean of it over the world's bodies")
    parser.add_argument("--initial-scale", type=float, default=None, help="start step scale [m]; with --unit-free a multiple of the body size")
    parser.add_argument("--world-root", type=float, default=0.0, help="share of chains that hang from a fixed point of the world")
    parser.add_argument("--joints", choices=("train", "all"), default="train", help="all: also the joint kinds that the first networks did not see")
    parser.add_argument("--floating", type=float, default=0.0, help="share of chains whose first link is a free body")
    parser.add_argument("--drives", type=float, default=0.0, help="share of chain worlds with a position drive on the joints")
    parser.add_argument("--assets", default=None, help="dataset folder of build_dataset.py: worlds of Newton's scenes and robots")
    parser.add_argument("--asset-worlds", type=int, default=1024)
    parser.add_argument("--asset-names", nargs="*", default=None, help="only these sources of the dataset")
    parser.add_argument("--asset-exclude", nargs="*", default=[], help="sources of the dataset to leave out")
    parser.add_argument("--body-cap", type=int, default=4000, help="most bodies that the copies of one source have together")
    parser.add_argument("--history-window", type=int, default=1,
                        help="number of earlier iterations whose gradient and update the network reads (LeCO: 1)")
    parser.add_argument("--acceleration-scale", type=float, help="start each rigid step with this acceleration times dt squared [m]")
    parser.add_argument("--inertial-scale", action="store_true", help="supply a residual-dependent length per body and coordinate group")
    parser.add_argument("--initialize-from", help="initialize network weights for a new run with a fresh optimizer")
    parser.add_argument("--short-horizons", action="store_true", help="continue sampling short trajectories after longer horizons unlock")
    parser.add_argument("--gradient-magnitude", action="store_true")
    step_sizes = parser.add_mutually_exclusive_group()
    step_sizes.add_argument("--dt-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                            help="sample dt uniformly in seconds per world at episode reset, including authored starts")
    step_sizes.add_argument("--step-rates", type=float, nargs="+", help="sample time steps of 1/rate seconds in both pools")
    parser.add_argument("--pulse-worlds", type=int, default=0, help="chain-pool worlds with a box at rest followed by a force and torque")
    parser.add_argument("--budgets", type=int, nargs="+", default=[10, 20, 30],
                        help="iteration counts per time step; each world takes one of them at random at each reset")
    parser.add_argument("--resume", default=None, help="a checkpoint of this run: continue after its step (new random states)")
    parser.add_argument("--graph-energy", action=argparse.BooleanOptionalAction, default=True,
                        help="replay fixed-topology energy and backward kernels on the rigid baseline")
    parser.add_argument("--graph-contacts", action=argparse.BooleanOptionalAction, default=True,
                        help="also replay margin-contact kernels in padded row buffers when energy graphs are enabled")
    parser.add_argument("--graph-network", action="store_true",
                        help="also capture the packed rigid training network and its parameter backward")
    parser.add_argument("--verify-cuda", action="store_true", help="Warp checks for a CUDA error after each kernel (names a failing kernel)")
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--scale-scope", choices=("world", "articulation", "body"), default="world")
    parser.add_argument("--step-history", choices=("carry", "clear", "keep-scale", "reset-scale"), default="carry")
    parser.add_argument("--scale-response", choices=("original", "log-reciprocal"), default="original")
    parser.add_argument("--pose-guess", choices=("full", "velocity", "adaptive-gravity", "mixed"), default="full")
    args = parser.parse_args()

    if args.dt_range and not (0 < args.dt_range[0] < args.dt_range[1] < math.inf):
        parser.error("--dt-range requires two finite, positive, increasing timesteps")
    rank, size = multigpu.initialize()
    global_worlds = multigpu.shard(args, rank, size)
    wp.config.verify_cuda = args.verify_cuda
    saved = torch.load(args.resume, map_location="cuda") if args.resume else None
    first = saved["step"] + 1 if saved else 1
    seed = args.seed + first - 1        # a resumed run takes new random states
    torch.manual_seed(seed)
    config = dict(NETWORK, history_window=args.history_window) if args.history_window != 1 else dict(NETWORK)
    if args.unit_free:
        config.update(isotropic_scale=args.scales == 1, initial_scale_unit="body", initial_scale=UNIT_FREE_SCALE,
                      rotation_unit="arc" if args.lever == "body" else "world_arc")
        if args.scales == 2:
            config.update(scale_split=True)
    if args.local_scale:
        config.update(scale_mode="per_node")
    if args.initial_scale is not None:
        config.update(initial_scale=args.initial_scale)
    if args.acceleration_scale is not None:
        config.update(initial_scale_unit="acceleration", initial_scale=args.acceleration_scale)
    if args.gradient_magnitude:
        config.update(use_gradient_magnitude=True)
    if args.inertial_scale:
        if not (args.local_scale and args.unit_free and args.scales == 2):
            parser.error("--inertial-scale needs --local-scale --unit-free --scales 2")
        config.update(initial_scale_unit="inertial", initial_scale=1. if args.initial_scale is None else args.initial_scale)
    if args.initial_linear_scale is not None and (not args.rigid_baseline or args.initial_scale is not None):
        parser.error("use --initial-linear-scale with --rigid-baseline and supply the linear scale only once")
    if args.rigid_baseline:
        if args.unit_free or args.local_scale or args.gradient_magnitude or args.acceleration_scale or args.inertial_scale:
            parser.error("--rigid-baseline uses native units, per-world scales and 42 direction/history features")
        linear_scale = config.pop("initial_scale")
        config.update(rigid_baseline=True, scale_carry_ratio=args.scale_carry_ratio, history_window=3, scale_split=True, scale_mode="global",
                      initial_linear_scale=linear_scale if args.initial_linear_scale is None else args.initial_linear_scale,
                      initial_rotational_scale=args.initial_rotational_scale, scale_scope=args.scale_scope,
                      step_history=args.step_history, pose_guess=args.pose_guess, scale_response=args.scale_response)
    if saved:
        if args.rigid_baseline and not saved["config"].get("rigid_baseline"):
            parser.error("the resume checkpoint is not a rigid baseline")
        config = saved["config"]
    baseline = config.get("rigid_baseline", False)
    network = LearnedOptimizer(**config).cuda().train()
    if args.initialize_from:
        network.load_state_dict(torch.load(args.initialize_from, map_location="cuda", weights_only=True)["network"])
    if saved:
        network.load_state_dict(saved["network"])
    schedule = SimpleNamespace(optimizer="muon", weight_decay=1.0e-6, learning_rate_schedule=[
        dict(step=0, rate=args.rate, interpolation="linear"), dict(step=args.steps, rate=1.0e-7, interpolation="cosine")])
    optimizers = build_optimizers(network, schedule)
    if saved and "optimizers" in saved:
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(saved["optimizers"][name])
    for parameter in network.parameters():
        torch.distributed.broadcast(parameter.detach(), src=0)
    seed += 104729 * rank  # independent simulation streams, shared initialized weights
    sampling = dict(timesteps=tuple(1.0 / rate for rate in args.step_rates)) if args.step_rates else {}
    if args.dt_range:
        sampling = dict(dt_range=tuple(args.dt_range))
    pools = {}
    if args.worlds:
        pools["chains"] = Pool(network, worlds=args.worlds, seed=seed, k_lin=tuple(args.k_lin), k_ang=tuple(args.k_ang),
                               k_contact=tuple(args.k_contact),
                               world_root=args.world_root, joints=TRAIN_JOINTS + (HELD_OUT_JOINTS if args.joints == "all" else ()),
                               floating=args.floating, drives=args.drives, damping=args.damping, damping_time=tuple(args.damping_time),
                               budgets=tuple(args.budgets), pulse_worlds=args.pulse_worlds, **sampling)
    if args.assets:
        names = args.asset_names
        if args.asset_exclude:
            listed = [path.stem for path in sorted(Path(args.assets).glob("*.json")) if path.name != "manifest.json"]
            names = [name for name in (names or listed) if name not in args.asset_exclude]
        limits = dict(k_lin=tuple(args.k_lin), k_ang=tuple(args.k_ang), k_contact=tuple(args.k_contact)) if args.asset_limits else {}
        pools["assets"] = AssetPool(network, args.assets, worlds=args.asset_worlds, seed=seed + 1, names=names, body_cap=args.body_cap,
                                    authored_share=args.authored_share, spread=args.asset_spread, damping=args.damping, damping_time=tuple(args.damping_time),
                                    budgets=tuple(args.budgets), **sampling, **limits)
    worlds = sum(pool.model.worlds for pool in pools.values())
    unlock = max(1, args.steps // 100)
    output = Path(args.output)
    run_output = output
    output = run_output / f"rank-{rank}"
    output.mkdir(parents=True, exist_ok=True)
    (output / ("config.json" if not saved else f"config_from_{first}.json")).write_text(json.dumps(dict(
        network=config, args=vars(args), rank=rank, world_size=size, global_worlds=global_worlds, ranges={name: pool.ranges for name, pool in pools.items()},
        budgets={name: pool.budgets for name, pool in pools.items()},
        sources={source.name: copies for source, copies in zip(pools["assets"].sources, pools["assets"].copies)} if "assets" in pools else {})))
    log = (output / "train.jsonl").open("a")
    print(json.dumps(dict(event="start", rank=rank, world_size=size, global_worlds=global_worlds, first_step=first, parameters=sum(p.numel() for p in network.parameters()), worlds=worlds,
                          pools={name: dict(worlds=pool.model.worlds, bodies=pool.model.bodies, joints=len(pool.model.joint_child))
                                 for name, pool in pools.items()})), flush=True)

    for pool_index, pool in enumerate(pools.values()):
        if network.pose_guess == "mixed":
            pool.sim.sample_training_initializations(seed + 2 + pool_index)
        pool.sim.contact_scale = args.contact_scale_start
        pool.failures = 0
        pool.reset(range(pool.model.worlds), active_horizons(first - 1, unlock))
        pool.sim.prepare()
        pool.sim.graph_network = baseline and args.graph_network
        if baseline and args.graph_energy:
            from leco._src.rigid.training_graph import capture_training_energy
            pool.sim.objective = capture_training_energy(pool.sim, graph_contacts=args.graph_contacts)
    started = time.monotonic()
    skipped = saved.get("skipped", 0) if saved else 0
    step = first - 1
    for pool in pools.values():
        pool.collider.keep_last = args.verify_cuda
    while (step - skipped if baseline else step) < args.steps:
        step += 1
        rate = learning_rate(schedule, step - skipped if baseline else step)
        for optimizer in optimizers.values():
            for group in optimizer.param_groups:
                group["lr"] = rate
        ramp = min(step / max(1.0, args.contact_ramp * args.steps), 1.0)
        contact_scale = args.contact_scale_start + ramp * (1.0 - args.contact_scale_start)
        network.zero_grad(set_to_none=True)
        results, all_valid = {}, True
        for name, pool in pools.items():
            sim = pool.sim
            sim.contact_scale = sim.context.contact_scale = contact_scale
            after, valid = sim.iterate()
            results[name] = (after.detach(), valid)
            if all_valid and bool(valid.all()):
                after.sum().backward()      # the gradients of the pools add up
            else:
                all_valid = False
        if multigpu.synchronize(network, all_valid, global_worlds):
            for optimizer in optimizers.values():
                optimizer.step()
        else:
            skipped += 1
        logging = step % args.log_every == 0 or step == first
        record = dict(rank=rank, step=step, effective_updates=step - skipped)
        for name, pool in pools.items():
            sim = pool.sim
            after, valid = results[name]
            if logging:
                gain = ((sim.before - after) / (sim.before.abs() + 1.0e-3))[valid]
                record[name] = dict(objective=float(after[valid].mean()), relative_decrease=float(gain.mean()),
                                    log_scale=[round(v, 2) for v in sim.history.log_scale.flatten(0, -2).mean(0).tolist()])
                if args.dt_range:
                    record[name]["dt_min_s"] = float(sim.model.timestep.min())
                    record[name]["dt_max_s"] = float(sim.model.timestep.max())
            sim.accept(valid)
            done = sim.iteration >= sim.budget
            if bool(done.any()):
                sim.finish(done)
                finished = done.cpu()
                pool.steps_left[finished] -= 1
                state_bad = ~(torch.isfinite(sim.x).all(-1) & torch.isfinite(sim.q).all(-1) & (sim.x.abs().amax(-1) < 50.0)
                              & (sim.v.norm(dim=-1) < 200.0))
                bad_world = (torch.zeros(pool.model.worlds, dtype=torch.bool, device=sim.x.device).index_fill_(
                    0, pool.model.world[state_bad], True) | sim.frozen).cpu()
                reset = (finished & ((pool.steps_left <= 0) | bad_world)).nonzero().flatten().tolist()
                failed = (finished & bad_world).nonzero().flatten().tolist()
                pool.failures += len(failed)
                if hasattr(pool, "failures_by_source"):
                    for world in failed:
                        pool.failures_by_source[pool.world_source[world]] += 1
                if name == "chains" and args.pulse_worlds:
                    pool.apply_pulses()
                horizons = active_horizons(step, unlock)
                if args.short_horizons:
                    horizons = (1, 1, 2, 2, 4, 8) + horizons
                pool.reset(reset, horizons)
                try:
                    sim.prepare(done)
                except RuntimeError:        # a fault in Newton's collision kernels: keep the poses that it got
                    if pool.collider.last_body_q is not None:
                        np.savez(output / f"crash_{name}_{step}.npz", body_q=pool.collider.last_body_q,
                                 world_source=np.array(getattr(pool, "world_source", [])))
                    raise
            if logging:
                if sim.pose_generator is not None:
                    record[name]["pose_counts_full_velocity_adaptive"] = sim.pose_counts.tolist()
                record[name].update(resets=pool.resets, failures=pool.failures)
        if logging:
            record.update(rate=rate, contact_scale=contact_scale, skipped=skipped, horizons=list(active_horizons(step, unlock)),
                          seconds=round(time.monotonic() - started, 1))
            if "assets" in pools and step % (10 * args.log_every) == 0:
                pool = pools["assets"]
                share = pool.failures_by_source / np.maximum(pool.resets_by_source, 1)
                worst = np.argsort(-share)[:8]
                record["worst_sources"] = {pool.sources[i].name: [int(pool.failures_by_source[i]), int(pool.resets_by_source[i])]
                                           for i in worst if pool.failures_by_source[i]}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % (10 * args.log_every) == 0 or step == first:
                print(json.dumps(record), flush=True)
        if step % args.save_every == 0 or (step - skipped if baseline else step) == args.steps:
            if rank == 0:
                temp = run_output / f"weights_{step}.part"
                torch.save(dict(network=network.state_dict(), config=config, step=step, skipped=skipped,
                                optimizers={k: opt.state_dict() for k, opt in optimizers.items()}), temp)
                temp.replace(run_output / f"weights_{step}.pt")
            if "assets" in pools:
                pool = pools["assets"]
                (output / "sources.json").write_text(json.dumps({source.name: dict(
                    copies=int(pool.copies[i]), distinct_frames=int(np.count_nonzero(pool.frame_hits[i])), bank_frames=len(pool.frame_hits[i]), resets=int(pool.resets_by_source[i]), failures=int(pool.failures_by_source[i]))
                    for i, source in enumerate(pool.sources)}, indent=1))
                (output / "operating_points.json").write_text(json.dumps(dict(authored_resets=pool.authored_resets,
                    timestep_rounding_digits=4 if args.dt_range else 9,
                    samples=[dict(budget=b, timestep=h, resets=n) for (b, h), n in sorted(pool.operating_hits.items())]), indent=1))


    log.close()
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
