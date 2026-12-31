"""Stress-test the low-stiffness tail on matched procedural stacks with Newton VBD."""

import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path

import newton
import numpy as np
import warp as wp
from leco._src.config import load_config
from leco._src.data.unit_tests import UnitTestDataset, _Scene
from leco._src.sim.model import TetMaterial


def volumes(x, indices):
    v = x[indices]
    return np.linalg.det(v[:, 1:] - v[:, :1]) / 6


def stacks(cfg, dt, count, first_seed):
    ds = UnitTestDataset(cfg.data, cfg.seed, cfg.physics)
    original = UnitTestDataset(replace(cfg.data, soma_root=None), cfg.seed, cfg.physics)
    choices = []
    for seed in range(first_seed, first_seed + 3000):
        scene = _Scene(np.random.default_rng(seed), 128, dt, 0.002, 9.81)
        if (
            not original._solid(scene)
            or scene.info["support"] != "ground"
            or scene.info["action"] != "none"
            or scene.rest
        ):
            continue
        scene.info["support_y"] = 0.0
        old = copy.deepcopy(scene.solids)
        before = copy.deepcopy(scene.info["solids"])
        if not ds._load_screen(scene):
            continue
        # Select by the load in the original draw, before observing any simulation.
        risk = max(
            max(s["gravity_load"], s["impact_load"]) * s["young_modulus"] / m["material"]["young_modulus"]
            for s, m in zip(scene.info["solids"], old, strict=False)
        )
        scene.solids = copy.deepcopy(old)
        scene.info["solids"] = before
        ds._balance_stack(scene, np.array([0.0, 1.0, 0.0]))
        if ds._load_screen(scene):
            choices.append((risk, seed, scene, old))
        if len(choices) == 6 * count:
            break
    return sorted(choices, reverse=True)[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--first-seed", type=int, default=5000)
    parser.add_argument("--dt", type=float, default=1 / 300)
    args = parser.parse_args()
    cfg = load_config(args.config)
    wp.init()
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    objects = []
    offset = 0
    for i, (risk, seed, scene, old) in enumerate(stacks(cfg, args.dt, args.count, args.first_seed)):
        for version in (0, 1):
            for j, s in enumerate(scene.solids if version else old):
                material = TetMaterial(**s["material"])
                x = np.roll(s["positions"], 1, axis=1)
                x[:, :2] += [2 * (i % 4) + version, 1.5 * (i // 4)]
                t = s["tets"]
                mu, lam = material.lame
                builder.add_soft_mesh(
                    pos=wp.vec3(0.0),
                    rot=wp.quat_identity(),
                    scale=1.0,
                    vel=wp.vec3(*np.roll(s["velocity"][0], 1)),
                    vertices=x.tolist(),
                    indices=t.ravel().tolist(),
                    density=material.density,
                    k_mu=mu,
                    k_lambda=lam,
                    k_damp=material.damping,
                    particle_radius=0.002,
                )
                index = scene.info.get("stack_order", list(range(len(old))))[j] if version else j
                info = {
                    "seed": seed,
                    "index": index,
                    "slot": j,
                    "policy": ("original", "v3")[version],
                    "E": material.young_modulus,
                    "start": scene.info["start"],
                    "risk": risk,
                    "min_volume": 1.0,
                    "max_inverted": 0.0,
                }
                objects.append((t + offset, volumes(x, t), info))
                offset += len(x)
    print("solids", len(objects), "vertices", offset, flush=True)  # noqa: T201
    builder.color()
    model = builder.finalize(device="cuda:0")
    model.soft_contact_ke = 1000.0
    model.soft_contact_kd = 0.0
    model.soft_contact_mu = 0.6
    solver = newton.solvers.SolverVBD(
        model=model,
        iterations=10,
        particle_enable_self_contact=True,
        particle_self_contact_margin=0.002,
        particle_self_contact_gap=0.008,
    )
    first, second = model.state(), model.state()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    control = model.control()
    for _ in range(128):
        first.clear_forces()
        pipeline.collide(first, contacts)
        solver.step(first, second, control, contacts, args.dt)
        first, second = second, first
        positions = first.particle_q.numpy().astype(float)
        if not np.isfinite(positions).all():
            raise ValueError("Nonfinite VBD simulation")
        for t, rest, info in objects:
            current = volumes(positions, t)
            info["min_volume"] = min(info["min_volume"], float(current.sum() / rest.sum()))
            info["max_inverted"] = max(info["max_inverted"], float(rest[current <= 0].sum() / rest.sum()))
    args.out.write_text(json.dumps([info for _, _, info in objects], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
