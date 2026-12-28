# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Build the same tabletop from a pinned, unmodified Newton FR3 with Franka Hand URDF."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import newton
import numpy as np
import warp as wp

H = 0.001
HOME = [0, 0, 0, -2.36, 0, 2.36, 0.415398, 0.039, 0.039]
# URDF has no servo gains. Arm gains follow Newton's ik_cube_stacking example.
KP = [4500, 4500, 3500, 3500, 2000, 2000, 2000, 600, 600]
KD = [450, 450, 350, 350, 200, 200, 200, 10, 10]


@dataclass(frozen=True)
class Task:
    name: str
    robots: int
    pickup: tuple
    goal: tuple
    half: tuple
    mass: float
    help: str


TASKS = {
    a.name: a
    for a in (
        Task(
            "place",
            1,
            (-0.045, -0.115),
            (0.055, 0.108),
            (0.022, 0.022, 0.030),
            0.075,
            "Pick up a block, cross the table and set it inside a marked goal.",
        ),
        Task(
            "cylinder",
            1,
            (0.015, 0.104),
            (-0.048, -0.10),
            (0.022, 0.022, 0.038),
            0.068,
            "Transfer a cylindrical part while keeping its axis upright.",
        ),
        Task(
            "stack",
            1,
            (-0.04, -0.11),
            (0.035, 0.106),
            (0.023, 0.023, 0.023),
            0.065,
            "Stack a second cube on a free first cube.",
        ),
        Task(
            "carry",
            2,
            (0, -0.09),
            (0, 0.105),
            (0.171, 0.021, 0.027),
            0.185,
            "Lift a beam by opposite ends, transport and release.",
        ),
        Task(
            "socket",
            1,
            (-0.025, -0.094),
            (0.022, 0.115),
            (0.019, 0.020, 0.033),
            0.08,
            "Seat a rectangular peg in a four-wall fixture with 3 mm clearance per side.",
        ),
        Task(
            "divider",
            1,
            (0.015, -0.12),
            (-0.048, 0.106),
            (0.029, 0.020, 0.026),
            0.125,
            "Clear a raised barrier without touching it during transport.",
        ),
        Task(
            "payload",
            2,
            (0, -0.10),
            (0, 0.107),
            (0.171, 0.021, 0.027),
            0.185,
            "Move a beam while balancing a second free block on top.",
        ),
        Task(
            "push",
            1,
            (-0.103, 0.02),
            (0.036, 0.02),
            (0.024, 0.024, 0.022),
            0.115,
            "Push a block into a second free slider and park both in line.",
        ),
        Task(
            "baton",
            2,
            (-0.064, -0.09),
            (0.06, 0.100),
            (0.102, 0.021, 0.027),
            0.075,
            "Attempt a single-ended transfer of a smooth bar. No mechanical stops.",
        ),
        Task(
            "drawer",
            1,
            (-0.014, -0.024),
            (-0.143, -0.024),
            (0.018, 0.021, 0.024),
            0.045,
            "Open a passive slide by its handle while a loose cube rides inside.",
        ),
        Task(
            "load",
            2,
            (-0.014, -0.024),
            (-0.143, -0.024),
            (0.018, 0.021, 0.024),
            0.045,
            "One arm opens the drawer. The partner lifts a block and places it inside.",
        ),
        Task(
            "handover",
            2,
            (-0.064, -0.09),
            (0.06, 0.100),
            (0.102, 0.021, 0.027),
            0.075,
            "Transfer support in free space, then set the part down with the receiver.",
        ),
    )
}


def source():
    return (
        Path(
            os.environ.get(
                "FR3_ASSET",
                Path.home() / ".cache/newton/newton-assets_franka_emika_panda_6653f28a_f8fb7abc/franka_emika_panda",
            )
        )
        / "urdf/fr3_franka_hand.urdf"
    )


def transform(p, yaw=0.0):
    return wp.transform(wp.vec3(*p), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw)))


@lru_cache(maxsize=2)
def arm(condense):
    robot = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(robot)
    robot.add_urdf(
        str(source()),
        floating=False,
        enable_self_collisions=True,
        parse_visuals_as_colliders=False,
        joint_damping_mode="passive",
    )
    assert robot.joint_dof_count == 9
    robot.joint_q[:9] = HOME
    robot.joint_target_q[:9] = HOME
    robot.joint_target_ke[:9] = KP
    robot.joint_target_kd[:9] = KD
    if condense:
        # Empty moving coordinate frames would otherwise become kinematic anchors in maximal.
        remove = {"fr3_joint8", "fr3_hand_tcp_joint"}
        keep = [j for j, label in enumerate(robot.joint_label) if label.split("/")[-1] not in remove]
        robot.collapse_fixed_joints(joints_to_keep=keep)
    return robot


def build(task, condense=False):
    b = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    for i in range(task.robots):
        robot = arm(condense)
        b.add_builder(robot, xform=transform([-0.50 if i == 0 else 0.50, 0.0, 0.0], i * np.pi), label_prefix=f"arm{i}")
    b.add_shape_box(-1, xform=transform([0.0, 0.0, -0.032]), hx=0.70, hy=0.41, hz=0.032, label="table")

    def add(name, p, half, mass, cylinder=False):
        x, y, z = half
        bid = b.add_body(xform=transform([*p, z + 0.0005]), label=name)
        volume = 2 * np.pi * x * x * z if cylinder else 8 * x * y * z
        cfg = b.ShapeConfig(density=mass / volume, mu=0.75, gap=0.0, margin=0.0)
        if cylinder:
            b.add_shape_cylinder(bid, radius=x, half_height=z, cfg=cfg)
        else:
            b.add_shape_box(bid, hx=x, hy=y, hz=z, cfg=cfg)

    if task.name in ("drawer", "load"):
        origin = transform([*task.pickup, 0.052])
        bid = b.add_link(xform=origin, label="part")
        slide = b.add_joint_prismatic(
            -1,
            bid,
            parent_xform=origin,
            axis=(-1.0, 0.0, 0.0),
            limit_lower=0.0,
            limit_upper=0.14,
            damping=1.5,
            friction=0.15,
            label="rail",
        )
        b.add_articulation([slide])

        def panel(position, half, mass):
            b.add_shape_box(
                bid,
                xform=transform(position),
                hx=half[0],
                hy=half[1],
                hz=half[2],
                cfg=b.ShapeConfig(density=float(mass / (8 * np.prod(half))), gap=0.0, mu=0.75),
            )

        panel([0.0, 0.0, 0.0], task.half, task.mass)
        panel([0.108, 0.0, -0.042], [0.09, 0.081, 0.006], 0.145)
        for sign in (-1, 1):
            panel([0.108 + sign * 0.087, 0.0, -0.018], [0.003, 0.081, 0.018], 0.02)
            panel([0.108, sign * 0.078, -0.018], [0.084, 0.003, 0.018], 0.02)
        # Handle meets the front panel. The passive slide supports the tray 4 mm above the bench.
        cargo = b.add_body(
            xform=transform([0.094, -0.024, 0.0395] if task.name == "drawer" else [0.133, 0.154, 0.0235]), label="cargo"
        )
        b.add_shape_box(cargo, hx=0.022, hy=0.022, hz=0.023, cfg=b.ShapeConfig(density=760.0, mu=0.65, gap=0.0))
        return b
    add("part", task.pickup, task.half, task.mass, task.name == "cylinder")
    if task.name == "stack":
        add("support", task.goal, (0.031, 0.031, 0.023), 0.15)
    if task.name == "payload":
        cargo = b.add_body(xform=transform([*task.pickup, 0.071]), label="cargo")
        b.add_shape_box(cargo, hx=0.017, hy=0.016, hz=0.016, cfg=b.ShapeConfig(density=720.0, mu=0.6, gap=0.0))
    if task.name == "push":
        add("slider", (task.pickup[0] + 0.087, task.pickup[1]), (0.024, 0.024, 0.022), 0.09)
    if task.name == "handover":
        # A flanged extrusion. Upper and lower ledges, sized for the actual offset between pad and shank.
        bid = b.body_label.index("part")
        for sign in (-1, 1):
            b.add_shape_box(
                bid,
                xform=transform([0.0, sign * 0.025, 0.01565]),
                hx=0.102,
                hy=0.004,
                hz=0.004,
                cfg=b.ShapeConfig(density=300.0, mu=0.75, gap=0.0),
            )
            b.add_shape_box(
                bid,
                xform=transform([0.0, sign * 0.025, -0.0121]),
                hx=0.102,
                hy=0.004,
                hz=0.004,
                cfg=b.ShapeConfig(density=300.0, mu=0.75, gap=0.0),
            )
    if task.name == "divider":
        b.add_shape_box(-1, xform=transform([0.0, 0.0, 0.032]), hx=0.19, hy=0.012, hz=0.032, label="divider")
    if task.name == "socket":
        x, y = task.goal
        for sign in (-1, 1):
            b.add_shape_box(
                -1, xform=transform([x + sign * 0.028, y, 0.009]), hx=0.006, hy=0.035, hz=0.009, label=f"rail_x{sign}"
            )
            b.add_shape_box(
                -1, xform=transform([x, y + sign * 0.029, 0.009]), hx=0.022, hy=0.006, hz=0.009, label=f"rail_y{sign}"
            )
    return b


def assemble(task, xml=None):
    """Compile the native model once. The stored Newton builder remains authoritative for both consumers."""
    wp.set_device("cpu")
    b = build(task)
    n = b.finalize(device="cpu")
    s = newton.solvers.SolverMuJoCo(
        n,
        use_mujoco_cpu=True,
        use_mujoco_contacts=True,
        integrator="implicitfast",
        cone="pyramidal",
        solver="newton",
        jacobian="dense",
        iterations=100,
        ls_iterations=50,
        save_to_mjcf=xml,
    )
    m = s.mj_model
    m.opt.timestep = H
    m.geom_solref[:, 0] = 0.006
    m.geom_solimp[:, :2] = [0.98, 0.995]
    return b, n, s
