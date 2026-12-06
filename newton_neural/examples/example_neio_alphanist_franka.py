# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A Franka arm picks up the AlphaNIST parts, one after the other, in one native SolverNeIO scene.

The arm, its two fingers and the three loose parts are dynamic bodies of the same solver. The arm follows joint
targets from inverse kinematics on its joint drives; the fingers hold a part by friction. For each part the arm
moves above it, goes down, closes, lifts the part, shows it, puts it back and opens.

Run with the Newton USD importer and the interactive viewer:

    uv run --extra examples --with 'newton[importers]==1.8.0' -m newton_neural.examples neio_alphanist_franka

The Franka description comes from the Newton assets (needs GitPython for the download). The parts come from the
Isaac 6.2 Factory assets, as in `neio_alphanist_assets`.

Success criteria (`--viewer null --num-frames 1500 --test`):
- Every pose and velocity is finite, and the fixtures did not move.
- Each part was more than 0.1 m above the table at some time.

Known fault: the grasp of the D-sub plug is not reliable yet, so the test fails for `dsub`. The two pegs pass
(`--pairs round-12mm rectangular-8mm`).
"""

import argparse
from pathlib import Path

import newton
import newton.examples
import newton.ik as ik
import newton.utils
import newton.viewer
import numpy as np
import warp as wp

from newton_neural.examples.example_neio_alphanist_assets import PAIRS, add_asset, asset_path
from newton_neural.examples.neio_scene import ExampleNeIO, create_parser, finish, look_at

READY = (0.0, 0.024, 0.0, -2.368, 0.0, 2.392, 0.785)
"""Arm joint angles of the start pose [rad]: the tool points down."""

ARM_DOFS = 9
"""Seven arm joints and two finger joints."""

FINGER_TO_TCP = (0.0, -0.02, 0.045)
"""Tool centre point in the frame of the left finger at ``FINGER_OPEN`` [m]: the middle between the finger pads."""

FINGER_OPEN = 0.02
"""Finger joint position when the hand is open [m]."""

BASE = (-0.5, 0.0, 0.0)
"""Position of the arm base [m]."""

# Per pair: height of the grasp above the origin of the part [m], and half the width between the finger pads [m].
GRASP = {
    "round-12mm": (0.035, 0.006),
    "rectangular-8mm": (0.035, 0.0035),
    "dsub": (0.010, 0.0064),  # low, across the flange: higher up the pads slip off the shell
}

SQUEEZE = 0.004
"""How far the finger targets go past the surface of the part [m]; the drive stiffness turns it into the grip."""

PART_MASS = {"dsub": 0.005}
"""Mass of a loose part [kg] where the scene does not take the mass of the asset. The D-sub plug of the asset has
40 g; the AlphaNIST replay steps it with 5 g."""

LIFT_HEIGHT = 0.2
"""Height of the tool above the table when it shows a part [m]."""

# One pick: (name, duration [s], tool height: "above" | "grasp" | "lift", hand closed).
PHASES = (
    ("move above", 1.5, "above", False),
    ("go down", 1.0, "grasp", False),
    ("close", 0.6, "grasp", True),
    ("lift", 1.2, "lift", True),
    ("show", 0.8, "lift", True),
    ("put back", 1.2, "grasp", True),
    ("open", 0.5, "grasp", False),
    ("go up", 0.8, "above", False),
)


def add_franka(builder: newton.ModelBuilder) -> int:
    """Add the arm with stiff joint drives and return the body index of its last link.

    Only the fingers collide. The fixed joints of the description merge their bodies: the hand, the flange and the
    tool centre point become part of the last link, because the solver does not move a body without mass.
    """
    builder.add_urdf(
        newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf",
        xform=wp.transform(wp.vec3(*BASE), wp.quat_identity()),
        floating=False,
        enable_self_collisions=False,
        parse_visuals_as_colliders=False,
        collapse_fixed_joints=True,
    )
    builder.joint_q[:ARM_DOFS] = [*READY, FINGER_OPEN, FINGER_OPEN]
    builder.joint_target_q[:ARM_DOFS] = builder.joint_q[:ARM_DOFS]
    builder.joint_target_ke[:ARM_DOFS] = [5000.0] * 7 + [1000.0] * 2
    builder.joint_target_kd[:ARM_DOFS] = [300.0] * 7 + [20.0] * 2
    (last,) = (i for i, label in enumerate(builder.body_label) if label.endswith("fr3_link7"))
    for shape in range(builder.shape_count):
        if 0 <= builder.shape_body[shape] <= last:
            builder.shape_flags[shape] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
    return last


def smoothstep(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class Example(ExampleNeIO):
    """The arm picks up each selected part, shows it and puts it back."""

    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        if not wp.get_device().is_cuda:
            raise ValueError("Select a CUDA device to build the signed distance fields for the AlphaNIST meshes.")
        self.pairs = list(args.pairs)

        arm = newton.ModelBuilder()
        self.hand = add_franka(arm)
        self.model_ik = arm.finalize()

        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        add_franka(builder)
        self.fixtures, self.parts = [], []
        for i, pair in enumerate(self.pairs):
            fixture, part, height = PAIRS[pair]
            y = (i - (len(self.pairs) - 1) / 2) * 0.12
            self.fixtures.append(add_asset(builder, asset_path(fixture, args.asset_dir), (0.1, y, height), fixed=True))
            # the part stands on the table in front of its fixture
            self.parts.append(add_asset(builder, asset_path(part, args.asset_dir), (0.0, y, 0.0005), fixed=False))
        for pair, part in zip(self.pairs, self.parts, strict=True):
            if pair in PART_MASS:
                scale = PART_MASS[pair] / builder.body_mass[part]
                builder.body_mass[part] *= scale
                builder.body_inv_mass[part] /= scale
                builder.body_inertia[part] = builder.body_inertia[part] * scale
                builder.body_inv_inertia[part] = builder.body_inv_inertia[part] * (1.0 / scale)
        model = finish(builder)
        # the rest pose of the model must be the pose of the joint coordinates: the joint drives measure from it
        newton.eval_fk(model, model.joint_q, model.joint_qd, model)
        self.fixture_poses = model.body_q.numpy()[self.fixtures]
        self.highest = np.zeros(len(self.parts))
        self.phase_name = "start"

        super().__init__(
            viewer,
            args,
            model,
            sim_dt=1 / 240,
            camera=look_at((0.55, -0.75, 0.45), (-0.05, 0.0, 0.1)),
            solver_options={
                "compile": args.compile,
                "iterations": args.iterations,
                # With the step scale per world, the tf32 products of the default change the output of the network
                # by 6 % in this scene, more than the 2 % that the solver accepts in its first step.
                "precision": "fp32",
                "rigid_body_contact_buffer_size": 256,
            },
        )
        self._setup_ik()

    # ------------------------------------------------------------------------------------------- inverse kinematics
    def _setup_ik(self) -> None:
        state = self.model_ik.state()
        newton.eval_fk(self.model_ik, self.model_ik.joint_q, self.model_ik.joint_qd, state)
        poses = state.body_q.numpy()
        # the left finger is the body after the last link; at the start pose the hand is open by FINGER_OPEN
        tool = wp.transform_point(wp.transform(*poses[self.hand + 1]), wp.vec3(*FINGER_TO_TCP))
        self.tcp_offset = wp.transform_point(wp.transform_inverse(wp.transform(*poses[self.hand])), tool)
        self.home = self._tool(poses[self.hand])
        self.down = poses[self.hand, 3:].copy()  # rotation of the last link in the start pose: the tool points down
        dofs = self.model_ik.joint_coord_count
        self.ik_position = ik.IKObjectivePosition(
            link_index=self.hand,
            link_offset=self.tcp_offset,
            target_positions=wp.array([wp.vec3(*self.home)], dtype=wp.vec3),
        )
        rotation = ik.IKObjectiveRotation(
            link_index=self.hand,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array([wp.vec4(*self.down)], dtype=wp.vec4),
        )
        limits = ik.IKObjectiveJointLimit(
            joint_limit_lower=self.model_ik.joint_limit_lower[:dofs],
            joint_limit_upper=self.model_ik.joint_limit_upper[:dofs],
        )
        self.joint_q_ik = wp.clone(self.model_ik.joint_q[:dofs].reshape((1, dofs)))
        self.ik_solver = ik.IKSolver(
            model=self.model_ik,
            n_problems=1,
            objectives=[self.ik_position, rotation, limits],
            lambda_initial=0.1,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self.targets = self.control.joint_target_q.numpy()
        self.correction = np.zeros(3)  # slow correction of the tool position for the sag of the joint drives
        self.pick = 0  # index of the part the arm works on
        self.phase = 0
        self.phase_start = 0.0
        self.phase_from = self.home.copy()  # tool position at the start of the phase
        self.part_xy = None

    def _tool(self, link_pose: np.ndarray) -> np.ndarray:
        """Position of the tool centre point [m] for the pose of the last link."""
        return np.array(wp.transform_point(wp.transform(*link_pose), self.tcp_offset))

    def _tool_goal(self, where: str) -> np.ndarray:
        grasp_height, _ = GRASP[self.pairs[self.pick]]
        z = {"above": grasp_height + 0.08, "grasp": grasp_height, "lift": LIFT_HEIGHT}[where]
        return np.array([self.part_xy[0], self.part_xy[1], z])

    def drive(self, time: float) -> None:
        """Advance the pick sequence and write the joint targets of ``time`` [s]."""
        if not hasattr(self, "ik_solver"):
            return  # the frames that the base class steps before the inverse kinematics exist
        body_q = self.state_0.body_q.numpy()
        if self.pick < len(self.parts):
            if self.part_xy is None:
                self.part_xy = body_q[self.parts[self.pick], :2].copy()
            name, duration, where, closed = PHASES[self.phase]
            if time - self.phase_start >= duration:
                self.phase_from = self._tool_goal(where)
                self.phase_start = time
                self.phase += 1
                if self.phase == len(PHASES):
                    self.phase, self.pick, self.part_xy = 0, self.pick + 1, None
                    return self.drive(time)
                name, duration, where, closed = PHASES[self.phase]
            blend = smoothstep((time - self.phase_start) / duration)
            ideal = (1.0 - blend) * self.phase_from + blend * self._tool_goal(where)
            _, half_width = GRASP[self.pairs[self.pick]]
            finger = max(half_width - SQUEEZE, 0.0) if closed else FINGER_OPEN
            self.phase_name = f"{self.pairs[self.pick]}: {name}"
        else:
            blend = smoothstep((time - self.phase_start) / 2.0)
            ideal = (1.0 - blend) * self.phase_from + blend * self.home
            finger = FINGER_OPEN
            self.phase_name = "home"

        # the joint drives sag a few millimetres under gravity: move the target by the error of the tool, slowly
        error = ideal - self._tool(body_q[self.hand])
        self.correction = np.clip(self.correction + 0.05 * error, -0.02, 0.02)
        goal = ideal + self.correction
        self.ik_position.set_target_positions(wp.array([wp.vec3(*goal)], dtype=wp.vec3))
        self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=24)
        self.targets[:7] = self.joint_q_ik.numpy()[0, :7]
        self.targets[7:ARM_DOFS] = finger
        self.control.joint_target_q.assign(self.targets)

    # ------------------------------------------------------------------------------------------------------ checks
    def test_post_step(self) -> None:
        self.highest = np.maximum(self.highest, self.state_0.body_q.numpy()[self.parts, 2])

    def test_final(self) -> None:
        self.require_finite()
        poses = self.state_0.body_q.numpy()
        print(f"After {self.frame} frames the highest position of each part was {np.round(self.highest, 3)} m.")
        self.require(np.allclose(poses[self.fixtures], self.fixture_poses, atol=1e-5), "a fixture moved")
        for pair, height in zip(self.pairs, self.highest, strict=True):
            self.require(height > 0.1, f"the arm lifted the part of {pair} to {height:.3f} m only")


if __name__ == "__main__":
    parser = create_parser()
    parser.add_argument("--pairs", nargs="+", choices=PAIRS, default=list(PAIRS), help="Assembly pairs, left to right.")
    parser.add_argument("--compile", action="store_true", help="Compile the learned updates with torch.compile.")
    parser.add_argument("--asset-dir", type=Path, help="Local Factory/NIST USD directory.")
    parser.add_argument("--iterations", type=int, default=10, help="Learned updates per physics substep.")
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
