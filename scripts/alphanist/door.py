# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise reduced angular channels with a Franka pushing a passive door outside AlphaNIST."""

import argparse
import json
import math
from pathlib import Path

import newton
import numpy as np
import warp as wp
from pilot import Trainer, build_optimizer

from newton_neural.nedo import SolverNeDOReduced

START = [0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.8, 0.005, 0.005]
DT = 0.005


def build_door(lab, worlds, lever):
    """Reuse the pinned Panda USD and drive settings. Each world has one extra revolute DOF."""
    asset = lab / "source/isaaclab_tasks/isaaclab_tasks/contrib/nist/assets/FrankaEmika/franka_panda_alphanist.usda"
    robot = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(robot)
    robot.add_usd(
        str(asset),
        floating=False,
        enable_self_collisions=False,
        load_visual_shapes=False,
        xform=wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -math.pi / 2)),
    )
    if [name.split("/")[-1] for name in robot.joint_label if "panda_joint" in name] != [
        f"panda_joint{i}" for i in range(1, 8)
    ]:
        raise ValueError("Unexpected Franka joint order")
    robot.joint_q[:] = START
    robot.joint_target_ke[:] = [600.0] * 4 + [250.0, 150.0, 50.0, 350.0, 0.0]
    robot.joint_target_kd[:] = [50.0] * 4 + [30.0, 25.0, 15.0, 175.0, 0.0]
    robot.joint_armature[:] = [0.6057] * 2 + [0.4625] * 2 + [0.2055] * 3 + [0.1] * 2
    robot.joint_effort_limit[:] = [87.0] * 4 + [12.0] * 3 + [70.0, 1.0]
    robot.custom_attributes["mujoco:gravcomp"].values.update(dict.fromkeys(range(11), 1.0))
    for field, value in [
        (robot.shape_material_ke, 1e6),
        (robot.shape_material_kd, 2000.0),
        (robot.shape_material_mu, 0.75),
    ]:
        field[:] = [value] * len(field)
    if not robot.constraint_mimic_joint0:
        robot.add_constraint_mimic(10, 9)
        robot.add_constraint_mimic(9, 10)
    panel = robot.add_link(label="panel")
    robot.add_shape_box(
        panel,
        hx=0.16,
        hy=0.008,
        hz=0.052,
        cfg=newton.ModelBuilder.ShapeConfig(density=240.0, ke=160000.0, kd=800.0, mu=0.75),
    )
    hinge = robot.add_joint_revolute(
        -1,
        panel,
        axis=newton.Axis.Z,
        label="hinge",
        parent_xform=wp.transform(wp.vec3(0.427 - 0.32 * lever, 0.105, 0.480), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.16, 0.0, 0.0), wp.quat_identity()),
        damping=0.08,
        limit_lower=0.0,
        limit_upper=0.55,
    )
    robot.add_articulation([hinge])
    batch = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(batch)
    for i in range(worlds):
        batch.add_world(robot, xform=wp.transform(wp.vec3(2.0 * i, 0.0, 0.0), wp.quat_identity()))
    return batch.finalize(device="cuda:0")


def reactions(engine):
    """Sum panel moments from contact-frame forces. Limit impulses are separate."""
    from mujoco_warp._src import support

    d = engine.mjw_data
    n = int(d.nacon.numpy()[0])
    torque = np.zeros(d.nworld)
    count = np.zeros(d.nworld, dtype=int)
    partners = [set() for _ in range(d.nworld)]
    if n:
        ids = wp.array(np.arange(n, dtype=np.int32), device=engine.device)
        forces = wp.empty(n, dtype=wp.spatial_vector, device=engine.device)
        support.contact_force(engine.mjw_model, d, ids, True, forces)
        mj = engine.mj_model
        body = mj.geom_bodyid[d.contact.geom.numpy()[:n]]
        sign = (body[:, 1] == mj.jnt_bodyid[-1]).astype(int) - (body[:, 0] == mj.jnt_bodyid[-1])
        worlds = d.contact.worldid.numpy()[:n]
        offset = d.contact.pos.numpy()[:n] - d.xanchor.numpy()[worlds, -1]
        f = forces.numpy()
        moments = np.cross(offset, f[:, :3]) + f[:, 3:]
        np.add.at(torque, worlds, sign * (moments * d.xaxis.numpy()[worlds, -1]).sum(1))
        loaded = abs(sign) * np.any(f != 0, axis=1)
        np.add.at(count, worlds, loaded)
        for i in np.flatnonzero(loaded):
            partner = body[i, 0 if sign[i] > 0 else 1]
            partners[worlds[i]].add(mj.body(int(partner)).name)
    return torque, count, [sorted(names) for names in partners]


def run(args):
    """Approach, push, hold and withdraw using a smooth base-joint target."""
    lab, worlds, steps = args.isaaclab, args.worlds, args.steps
    model = build_door(lab, worlds, args.lever)
    a, b = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, a)
    control = model.control()
    targets = np.tile(np.array([*START, 0.0], dtype=np.float32), (worlds, 1))
    targets[:, 7:9] = 0.0
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    factory = newton.solvers.SolverMuJoCo
    options = {}
    if args.train_updates or args.nedo_checkpoint:
        factory = SolverNeDOReduced
        options = {
            "optimizer": build_optimizer(args.scale_scope, "clear", args.nedo_checkpoint, door=True),
            "use_cuda_graph": False,
            "neural_iterations": args.iterations,
            "line_search": args.line_search,
        }
    engine = factory(
        model,
        **options,
        integrator="implicitfast",
        cone="pyramidal",
        iterations=100,
        ls_iterations=50,
        impratio=1.0,
        use_mujoco_contacts=False,
        update_data_interval=2,
        njmax=3000,
        nconmax=600,
    )
    if engine.mjw_model.nv != 10:
        raise ValueError("Expected the nine Franka coordinates and one door hinge")
    if args.train_updates:
        trainer = Trainer(engine.optimizer.weights, args.train_updates)
        engine._experiment = trainer.run
    trace = []
    for i in range(steps):
        t = i * DT
        ramp = np.clip(min(t / 0.55, (1.35 - t) / 0.55), 0.0, 1.0)
        targets[:, 0] = np.linspace(0.38, 0.54, worlds) * ramp * ramp * (3.0 - 2.0 * ramp)
        if worlds > 1:
            targets[0, 0] = 0.0
        control.joint_target_q.assign(targets.ravel())
        if i % 2 == 0:
            pipeline.collide(a, contacts, dt=DT)
        engine.step(a, b, control, contacts, DT)
        a, b = b, a
        a.clear_forces()
        q = a.joint_q.numpy().reshape(worlds, 10)
        d = engine.mjw_data
        torque, count, partners = reactions(engine)
        trace.append(
            {
                "step": i,
                "loaded_panel_contacts": count.tolist(),
                "loaded_by": partners,
                "contact_moment": torque.tolist(),
                "hinge": q[:, -1].tolist(),
                "base": q[:, 0].tolist(),
                "contacts": int(contacts.rigid_contact_count.numpy()[0]),
                "reaction": d.qfrc_constraint.numpy()[:, -1].tolist(),
                "rows": d.nefc.numpy().tolist(),
                "limits": d.nl.numpy().tolist(),
                "equalities": d.ne.numpy().tolist(),
                "finger": a.body_q.numpy().reshape(worlds, -1, 7)[:, 9, :3].tolist(),
            }
        )
    if args.train_updates:
        trainer.save(args.output.with_suffix(".pt"), engine)
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaaclab", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lever", type=float, choices=(0.25, 0.5, 0.75), default=0.5)
    parser.add_argument("--nedo-checkpoint", type=Path)
    parser.add_argument("--line-search", action="store_true", help="Search along each NeDO direction")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--train-updates", type=int, default=0)
    parser.add_argument("--scale-scope", choices=("world", "embodiment"), default="embodiment")
    args = parser.parse_args()
    if args.line_search and not (args.train_updates or args.nedo_checkpoint):
        parser.error("--line-search requires NeDO training or a NeDO checkpoint")
    if min(args.worlds, args.steps, args.iterations) < 1 or not 0 <= args.train_updates <= args.steps * args.iterations:
        parser.error("Choose positive counts and a training budget within the trace")
    if (
        args.output.suffix != ".json"
        or args.output.exists()
        or (args.train_updates and args.output.with_suffix(".pt").exists())
    ):
        parser.error("Choose a fresh .json trace and a fresh .pt sibling for training")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    trace = run(args)
    args.output.write_text(json.dumps(trace, allow_nan=False))
    print("Maximum angles", np.max([t["hinge"] for t in trace], axis=0))
