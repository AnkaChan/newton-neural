"""Replay AlphaNIST with each NeIO checkpoint's optimizer, or an explicit weights-only comparison."""

import argparse
import faulthandler
import hashlib
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import mujoco_warp
import newton
import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
faulthandler.register(signal.SIGUSR1)
bootstrap = argparse.ArgumentParser(add_help=False)
bootstrap.add_argument("--isaaclab", type=Path, required=True, help="Public Isaac Lab replay checkout")
location, _ = bootstrap.parse_known_args()
LAB = location.isaaclab.resolve()
for package in sorted((LAB / "source").iterdir()):
    if package.is_dir():
        sys.path.insert(0, str(package))

import gymnasium as gym
from benchmark import measure
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import configclass, to_dict
from isaaclab_newton.physics import MJWarpSolver, MJWarpSolverCfg
from isaaclab_newton.physics.newton_solver import solver_kwargs
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli
from legacy.network import replace_rigid_weights
from legacy.rigid import NeIORigid as LegacyOptimizer
from physics import SolverNeIOMuJoCo
from rsl_rl.runners import OnPolicyRunner

from newton_neural.neio import NeIORigid as PROptimizer

NEURAL_WEIGHTS = {
    "legacy": Path(__file__).parent / "runtime/legacy.pt",
    "pr2": ROOT / "newton_neural/_src/neio/weights/neio_rigid.pt",
}


class NeIOObjectiveSolver(MJWarpSolver):
    solver_class = SolverNeIOMuJoCo

    def build(self, model, mode, env_template):
        if mode != wp.DeterministicMode.NOT_GUARANTEED:
            raise ValueError("This replay covers the original nondeterministic physics setting")
        kwargs = solver_kwargs(self.solver_class, self.cfg, mode)
        kwargs.pop("ls_parallel", None)
        if model._has_body_variants:
            kwargs["separate_worlds"] = True

        def build_optimizer(solver):
            if self.cfg.comparison == "pipelines" and self.cfg.solver_version == "pr2":
                optimizer = PROptimizer(
                    checkpoint=NEURAL_WEIGHTS["pr2"],
                    scale_by="world",
                    history_at_step_start=self.cfg.history_at_step_start,
                )
                optimizer.bind(solver)
                return optimizer
            optimizer = LegacyOptimizer(
                solver,
                checkpoint=str(NEURAL_WEIGHTS["legacy"]),
                group_by="world",
                history_at_step_start=self.cfg.history_at_step_start,
                inference="compiled",
                network_dtype=torch.float32,
            )
            if self.cfg.solver_version == "pr2":
                replace_rigid_weights(optimizer.network, str(NEURAL_WEIGHTS["pr2"]))
            return optimizer

        with torch.random.fork_rng(devices=[model.device.ordinal]):
            return self.solver_class(model, optimizer_factory=build_optimizer, **kwargs)


@configclass
class NeuralObjectiveCfg(MJWarpSolverCfg):
    class_type = NeIOObjectiveSolver
    neural_iterations: int = 60
    precision: str = "fp32"
    compile: bool = True
    checkpoint: str | None = None
    history_at_step_start: str = "clear"
    oracle: bool = False
    solver_version: str = "pr2"
    comparison: str = "pipelines"


parser = argparse.ArgumentParser(description=__doc__, parents=[bootstrap])
parser.add_argument("--solver", choices=["legacy", "pr2", "mjwarp"], default="pr2")
parser.add_argument(
    "--comparison",
    choices=["pipelines", "weights-only"],
    default="pipelines",
    help="Use each checkpoint's optimizer/history (default), or put both weights in the older optimizer",
)
parser.add_argument("--iterations", type=int, default=60)
parser.add_argument("--precision", choices=["fp32", "tf32", "fp16", "bf16"], default="fp32")
parser.add_argument("--history", choices=["clear", "carry", "keep_scale"], default="clear")
parser.add_argument("--duration-s", type=float, default=14)
parser.add_argument("--task", default="IsaacContrib-Factory-Variant-Franka")
parser.add_argument(
    "--checkpoint",
    type=Path,
    default=LAB / "source/isaaclab_tasks/isaaclab_tasks/contrib/nist/checkpoints/model_27000.pt",
)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--benchmark-steps", type=int, default=100, help="Additional timed actions; 0 disables timing")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, required=True)
add_launcher_args(parser)
args, overrides = setup_preset_cli(parser)
cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides)
cfg.scene.num_envs = args.num_envs
cfg.seed = agent_cfg.seed = args.seed
if args.device is not None:
    cfg.sim.device = agent_cfg.device = args.device
if args.solver != "mjwarp":
    original = cfg.sim.physics.solver_cfg
    fields = {name: getattr(original, name) for name in original.__dict__ if name != "class_type"}
    cfg.sim.physics.solver_cfg = NeuralObjectiveCfg(
        **fields,
        neural_iterations=args.iterations,
        precision=args.precision,
        history_at_step_start=args.history,
        solver_version=args.solver,
        comparison=args.comparison,
    )
    if args.precision != "fp32":
        parser.error("The AlphaNIST comparisons use FP32")
if args.num_envs < 1 or args.duration_s <= 0 or args.iterations < 0 or args.benchmark_steps < 0:
    parser.error("Environment count and duration must be positive; iterations and benchmark steps must be nonnegative")
identity = {
    "pr": "https://github.com/newton-physics/newton-neural/pull/2",
    "repository_revision": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
    "task_revision": subprocess.check_output(["git", "-C", str(LAB), "rev-parse", "HEAD"], text=True).strip(),
    "policy_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    "solver": args.solver,
    "num_envs": args.num_envs,
    "seed": args.seed,
    "overrides": overrides,
    "neural_iterations_per_substep": args.iterations if args.solver != "mjwarp" else None,
    "precision": args.precision,
    "history_at_step_start": args.history,
    "comparison": "native_pipelines" if args.comparison == "pipelines" else "network_weights_only",
    "integration": "MuJoCo Warp physics, "
    + ("numerical solver" if args.solver == "mjwarp" else "NeIO acceleration constraint optimizer"),
    "source_sha256": hashlib.sha256((Path(__file__).parent / "physics.py").read_bytes()).hexdigest(),
    "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "physics_tick_dt": cfg.sim.dt,
    "substeps_per_tick": cfg.sim.physics.num_substeps,
    "solver_config": to_dict(cfg.sim.physics.solver_cfg),
}
print(json.dumps(identity, indent=2, default=str), flush=True)
args.output.parent.mkdir(parents=True, exist_ok=True)
with launch_simulation(cfg, args):
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent_cfg.clip_actions)
    try:
        runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
        runner.load(str(args.checkpoint.resolve()))
        print("Loaded AlphaNIST policy checkpoint", flush=True)
        raw = env.unwrapped
        policy = runner.get_inference_policy(device=raw.device)
        variants = raw.event_manager.get_term_cfg("assembly_variants").func
        backend = raw.sim.backend_manager.backend
        identity["actual_solver"] = type(backend.solver).__module__ + "." + type(backend.solver).__name__
        identity["policy_dt"] = float(raw.step_dt)
        identity["body_count"] = backend.model.body_count
        identity["joint_count"] = backend.model.joint_count
        identity["joint_armature_range"] = [
            float(backend.model.joint_armature.numpy().min()),
            float(backend.model.joint_armature.numpy().max()),
        ]
        identity["joint_mimic_count"] = int(np.count_nonzero(backend.model.joint_mimic_joint.numpy() >= 0))
        identity["legacy_mimic_count"] = int(backend.model.constraint_mimic_count)
        identity["dependency_versions"] = {
            module.__name__: module.__version__ for module in (newton, wp, mujoco, mujoco_warp, torch)
        }
        if args.solver != "mjwarp":
            neural_checkpoint = NEURAL_WEIGHTS[args.solver]
            identity["neio_checkpoint_sha256"] = hashlib.sha256(neural_checkpoint.read_bytes()).hexdigest()
            optimizer_type = type(backend.solver.rigid_optimizer)
            native_pr = args.comparison == "pipelines" and args.solver == "pr2"
            assert optimizer_type is (PROptimizer if native_pr else LegacyOptimizer)
            identity["neural_optimizer_implementation"] = optimizer_type.__module__ + "." + optimizer_type.__name__
            identity["neural_compilation"] = (
                "network only: fullgraph, dynamic=False; eager feature preparation and history"
                if native_pr
                else "iterate: fullgraph max-autotune-no-cudagraphs; commit: fullgraph"
            )
            identity["network_weight_mapping"] = (
                "scale_head.2 weight/bias rows: [0,0,0,1,1,1]; all other tensors unchanged"
                if args.solver == "pr2" and not native_pr
                else "unchanged"
            )
            optimizer_directory = ROOT / "newton_neural/_src/neio" if native_pr else Path(__file__).parent / "legacy"
            identity["optimizer_source_sha256"] = {
                name: hashlib.sha256((optimizer_directory / name).read_bytes()).hexdigest()
                for name in ("network.py", "learned.py", "rigid.py")
            }
            assert not backend.solver.oracle
            identity["numerical_solver_fallback"] = False
        count = round(args.duration_s / raw.step_dt)
        assert np.isclose(count * raw.step_dt, args.duration_s)
        completed = torch.zeros(raw.num_envs, dtype=torch.long, device=raw.device)
        successes, first_successes = torch.zeros_like(completed), torch.zeros_like(completed)
        variant_episodes = torch.zeros(len(variants.variant_names), dtype=torch.long, device=raw.device)
        variant_successes = torch.zeros_like(variant_episodes)
        term_counts = {
            name: torch.zeros((), dtype=torch.long, device=raw.device) for name in raw.termination_manager.active_terms
        }
        obs = env.get_observations()
        print("Initial observations ready", flush=True)
        torch.cuda.synchronize(raw.device)
        start = time.perf_counter()
        max_contacts = 0
        history = []
        with torch.inference_mode():
            for step in range(1, count + 1):
                previous_variants = variants.variant_ids.clone().long()
                actions = policy(obs)
                if not torch.isfinite(actions).all():
                    bad = torch.nonzero(~torch.isfinite(actions).all(dim=-1)).flatten().tolist()
                    raise RuntimeError(f"Nonfinite policy action at step {step}, environments {bad}")
                obs, _, dones, _ = env.step(actions)
                policy.reset(dones)
                selected = dones > 0
                successful = selected & raw.termination_manager.get_term("success")
                first_successes += (successful & (completed == 0)).long()
                completed += selected.long()
                successes += successful.long()
                variant_episodes += torch.bincount(previous_variants[selected], minlength=len(variant_episodes))
                variant_successes += torch.bincount(previous_variants[successful], minlength=len(variant_successes))
                for name, value in term_counts.items():
                    value += (selected & raw.termination_manager.get_term(name)).sum()
                if step % 10 == 0 or step == count:
                    torch.cuda.synchronize(raw.device)
                    elapsed = time.perf_counter() - start
                    episodes, wins = int(completed.sum()), int(successes.sum())
                    contact_count = int(backend.contacts.rigid_contact_count.numpy()[0])
                    if contact_count >= backend.contacts.rigid_contact_max:
                        raise RuntimeError("Global contact capacity exhausted")
                    max_contacts = max(max_contacts, contact_count)
                    if args.solver != "mjwarp":
                        if not torch.isfinite(backend.solver.last_residual).all():
                            raise RuntimeError("Nonfinite constraint residual")
                        if torch.count_nonzero(backend.solver.last_factor_status):
                            raise RuntimeError("Bilateral preconditioner factorization failed")
                    q = backend.state_0.body_q.numpy()
                    qd = backend.state_0.body_qd.numpy()
                    if not np.isfinite(q).all() or not np.isfinite(qd).all():
                        raise RuntimeError("Nonfinite physical state")
                    point = {
                        "step": step,
                        "simulated_s": step * raw.step_dt,
                        "elapsed_s": elapsed,
                        "successes": wins,
                        "episodes": episodes,
                        "max_linear_speed_m_s": float(np.linalg.norm(qd[:, :3], axis=1).max()),
                        "max_angular_speed_rad_s": float(np.linalg.norm(qd[:, 3:], axis=1).max()),
                    }
                    model = backend.model
                    kinds = model.joint_type.numpy()
                    fixed_anchor = np.isin(kinds, [int(newton.JointType.FIXED), int(newton.JointType.REVOLUTE)])
                    anchors = []
                    for body, local in (
                        (model.joint_parent.numpy(), model.joint_X_p.numpy()),
                        (model.joint_child.numpy(), model.joint_X_c.numpy()),
                    ):
                        anchor = local[:, :3].copy()
                        valid = body >= 0
                        pose = q[body[valid]]
                        local_pos = local[valid, :3]
                        quat_vec = pose[:, 3:6]
                        anchor[valid] = (
                            pose[:, :3]
                            + local_pos
                            + 2 * np.cross(quat_vec, np.cross(quat_vec, local_pos) + pose[:, 6:7] * local_pos)
                        )
                        anchors.append(anchor)
                    point["max_fixed_or_revolute_anchor_gap_m"] = float(
                        np.linalg.norm((anchors[0] - anchors[1])[fixed_anchor], axis=1).max()
                    )
                    history.append(point)
                    result = dict(
                        identity,
                        complete=step == count and args.benchmark_steps == 0,
                        evaluation_complete=step == count,
                        requested_duration_s=args.duration_s,
                        steps=step,
                        simulated_s_per_env=step * raw.step_dt,
                        episodes=episodes,
                        successes=wins,
                        success_rate=wins / episodes if episodes else None,
                        elapsed_s=elapsed,
                        first_episode_completed=int((completed > 0).sum()),
                        first_episode_successes=int(first_successes.sum()),
                        max_contacts=max_contacts,
                        termination_counts={name: int(value) for name, value in term_counts.items()},
                        variants={
                            name: {"episodes": int(variant_episodes[i]), "successes": int(variant_successes[i])}
                            for i, name in enumerate(variants.variant_names)
                        },
                        history=history,
                    )
                    temporary = args.output.with_suffix(".tmp")
                    temporary.write_text(json.dumps(result, indent=2, default=str))
                    temporary.replace(args.output)
                    print(
                        f"Progress {step}/{count}: {wins}/{episodes} successful episodes, {elapsed:.1f}s elapsed",
                        flush=True,
                    )
        if args.benchmark_steps:
            result["benchmark"] = measure(raw, env, policy, obs, args.benchmark_steps)
            result["complete"] = True
            temporary = args.output.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2, default=str))
            temporary.replace(args.output)
            print("Benchmark:", json.dumps(result["benchmark"], indent=2), flush=True)
    finally:
        env.close()
