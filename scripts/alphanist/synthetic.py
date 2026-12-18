# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Generate native reduced training problems from procedural Newton scenes alongside AlphaNIST."""

import newton
import torch
import warp as wp
from embodied import A8_BUDGETS
from joint_optimizer import SharedJointOptimizer
from mixed import NativeWindow
from pilot import native_solve

from newton_neural.nedo import SolverNeDOReduced


def pose(x, y, z):
    return wp.transform(wp.vec3(x, y, z), wp.quat_identity())


def pusher(builder):
    """Sweep a telescoping two-link arm across a loose block on the floor."""
    arm = builder.add_link()
    builder.add_shape_box(arm, hx=0.11, hy=0.022, hz=0.025)
    hinge = builder.add_joint_revolute(
        -1,
        arm,
        axis=newton.Axis.Z,
        parent_xform=pose(0, 0, 0.051),
        child_xform=pose(-0.11, 0, 0),
        limit_lower=-0.9,
        limit_upper=0.9,
        target_ke=8.0,
        target_kd=0.9,
        armature=0.01,
    )
    finger = builder.add_link()
    builder.add_shape_box(finger, hx=0.066, hy=0.023, hz=0.04)
    slide = builder.add_joint_prismatic(
        arm,
        finger,
        axis=newton.Axis.X,
        parent_xform=pose(0.18, 0, 0),
        limit_lower=-0.04,
        limit_upper=0.09,
        target_ke=160.0,
        target_kd=10.0,
        armature=0.01,
    )
    builder.add_articulation([hinge, slide])
    box = builder.add_body(xform=pose(0.31, 0, 0.043))
    builder.add_shape_box(box, hx=0.039, hy=0.039, hz=0.042)
    return [("hinge", "slide"), ("free",)]


def impact(builder):
    """Drop a floating three-link chain on a box and a rolling sphere."""
    links = [builder.add_link(xform=pose(0.0, 0.0, 0.23 + i * 0.12)) for i in range(3)]
    for link in links:
        builder.add_shape_box(link, hx=0.032, hy=0.028, hz=0.055)
    frames = {"parent_xform": pose(0, 0, 0.06), "child_xform": pose(0, 0, -0.06)}
    root = builder.add_joint_free(links[0])
    # Passive damping and rotor inertia keep the light links stable in repeated impacts at 5 ms.
    ball = builder.add_joint_ball(links[0], links[1], armature=0.004, damping=0.06, **frames)
    hinge = builder.add_joint_revolute(
        links[1],
        links[2],
        axis=newton.Axis.Y,
        limit_lower=-1.2,
        limit_upper=1.2,
        armature=0.004,
        damping=0.06,
        **frames,
    )
    builder.add_articulation([root, ball, hinge])
    box = builder.add_body(xform=pose(0, 0, 0.046))
    builder.add_shape_box(box, hx=0.067, hy=0.06, hz=0.045)
    sphere = builder.add_body(xform=pose(0.16, 0, 0.05))
    builder.add_shape_sphere(sphere, radius=0.048)
    return [("free", "ball", "hinge"), ("free",), ("free",)]


class SyntheticScene:
    """Keep independent state, contacts, warm starts and G2 history for one family of worlds."""

    def __init__(self, build, worlds, network, seed, device):
        self.name = build.__name__
        self.worlds = worlds
        scene = newton.ModelBuilder()
        trees = build(scene)
        builder = newton.ModelBuilder()
        builder.replicate(scene, copy_count=worlds)
        builder.add_ground_plane()
        self.model = builder.finalize(device=str(device))
        self.state, self.out = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.collision = newton.CollisionPipeline(self.model)
        self.contacts = self.collision.contacts()
        _, width, hidden, _, _ = network.metadata["layout"]
        opt = SharedJointOptimizer(
            trees,
            width=width,
            mlp_width=hidden,
            absolute_scale=True,
            previous_scale=True,
            scale_by="embodiment",
            acceleration_scale=True,
        )
        self.solver = SolverNeDOReduced(
            self.model,
            optimizer=opt,
            neural_iterations=max(A8_BUDGETS),
            iterations=100,
            ls_iterations=50,
            use_cuda_graph=False,
            njmax=256,
            nconmax=64,
        )
        # Share the actual parameters and optimizer state. Topology and history belong to the scene.
        opt.weights = network
        opt.frozen = torch.zeros(worlds, dtype=torch.bool, device=opt.log.device)
        opt.pending_resets = torch.zeros_like(opt.frozen)
        self.window = NativeWindow(self.solver)
        self.solver._experiment = self._capture
        self.observables = self.solver.observables({self.solver.ObservableKind.OVERFLOW})
        self.overflow = torch.zeros_like(wp.to_torch(self.observables.overflow))
        self.generator = torch.Generator(device=opt.log.device).manual_seed(seed)
        self.schedule_generator = torch.Generator(device=opt.log.device).manual_seed(seed + 100000)
        self.steps = 0
        self.samples = torch.zeros(max(A8_BUDGETS) + 1, dtype=torch.long, device=opt.log.device)
        self.constrained = torch.zeros(worlds, dtype=torch.long, device=opt.log.device)
        self.rows = self.constrained.clone()

    def _reset(self):
        self.solver.reset(self.state)
        q = wp.to_torch(self.state.joint_q).view(self.worlds, -1)
        v = wp.to_torch(self.state.joint_qd).view(self.worlds, -1)
        noise = torch.rand((self.worlds, 12), device=q.device, generator=self.generator) * 2 - 1
        if self.name == "pusher":
            side = torch.where(noise[:, 0] > 0, 1.0, -1.0)
            q[:, 0] = side * (0.54 + 0.15 * noise[:, 1])
            q[:, 1] = 0.02 * noise[:, 2]
            q[:, 2:4] += noise[:, 3:5] * 0.03
            target = wp.to_torch(self.control.joint_target_q).view(self.worlds, -1)
            target[:, 0] = -side * (0.67 + 0.18 * noise[:, 5])
            target[:, 1] = 0.035 + 0.04 * noise[:, 6]
            v[:, 2:4] = noise[:, 7:9] * 0.15
        else:
            q[:, :2] += noise[:, :2] * 0.045
            q[:, 2] += 0.07 * noise[:, 2]
            v[:, :2] = noise[:, 3:5] * 0.35
            v[:, 2] = -1.2 + noise[:, 5]
            v[:, 6:10] = noise[:, 6:10] * 4.0
            v[:, 16] = -0.7 + 0.45 * noise[:, 10]
            v[:, 17] = noise[:, 11] * 0.3
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)

    def _capture(self, solver):
        self.window.capture(self.steps % len(A8_BUDGETS))
        rows = wp.to_torch(solver.mjw_data.nefc)
        self.constrained += rows > 0
        self.rows += rows
        native_solve(solver)

    def collect(self, dt):
        invalid = torch.zeros((), dtype=torch.bool, device=self.samples.device)
        for _ in A8_BUDGETS:
            if self.steps % 96 == 0:
                self._reset()
            self.collision.collide(self.state, self.contacts)
            self.solver.step(self.state, self.out, self.control, self.contacts, dt, observables=self.observables)
            self.overflow.bitwise_or_(wp.to_torch(self.observables.overflow))
            self.state, self.out = self.out, self.state
            self.steps += 1
            invalid.logical_or_(~torch.isfinite(wp.to_torch(self.state.joint_qd)).all())
        failures = torch.stack((self.overflow.any(), invalid))
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(failures, op=torch.distributed.ReduceOp.MAX)
        if failures[0]:
            raise RuntimeError(f"Native constraint or collision buffer overflow in {self.name}")
        if failures[1]:
            raise RuntimeError(f"Nonfinite native trajectory in {self.name}")

    def statistics(self):
        totals = torch.cat((self.samples, self.constrained.sum().view(1), self.rows.sum().view(1)))
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(totals)
        return {
            "worlds_per_worker": self.worlds,
            "substeps_per_world": self.steps,
            "dofs": self.solver.mj_model.nv,
            "active_samples_by_iteration": totals[:-2].tolist(),
            "constrained_world_substeps": totals[-2].item(),
            "constraint_rows": totals[-1].item(),
        }
