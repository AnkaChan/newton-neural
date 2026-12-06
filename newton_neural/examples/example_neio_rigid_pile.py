# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeIO Rigid Pile: mixed rigid bodies fall on a pyramid of boxes.

The scene has 21 bodies: a pyramid of ten boxes, two compound bodies (an L and a T of two boxes each), two spheres,
two capsules, and a chain of five capsules on ball joints that falls across the pyramid.

Success criteria:
- After 300 frames (5 s) every pose and velocity is finite and no body is below the ground.
- The joints of the chain hold to 1 cm.
- No body moves faster than 0.5 m/s.

Runs:
- `python -m newton_neural.examples neio_rigid_pile`
- `python -m newton_neural.examples neio_rigid_pile --viewer null --num-frames 300 --test`
"""

import argparse
import math

import newton
import newton.examples
import newton.viewer
import numpy as np
import warp as wp

from newton_neural.examples.neio_scene import ExampleNeIO, create_parser, finish, look_at, shape_cfg, xform

BOX = (0.07, 0.07, 0.05)
"""Half extents of a pyramid box [m]."""

RADIUS = 0.022
"""Radius of a chain capsule [m]."""


def _axis_angle(x: float, y: float, z: float, angle: float) -> wp.quat:
    return wp.quat_from_axis_angle(wp.normalize(wp.vec3(x, y, z)), angle)


def _add_pyramid(builder: newton.ModelBuilder) -> None:
    """Ten boxes in rows of 4, 3, 2 and 1 along X."""
    pitch = 2.0 * BOX[0] + 0.012
    for row, count in enumerate((4, 3, 2, 1)):
        for i in range(count):
            x = (i - 0.5 * (count - 1)) * pitch
            body = builder.add_body(xform=xform(x, 0.0, BOX[2] + 0.004 + row * (2.0 * BOX[2] + 0.004)))
            builder.add_shape_box(body, hx=BOX[0], hy=BOX[1], hz=BOX[2], cfg=shape_cfg())


def _add_compounds(builder: newton.ModelBuilder) -> None:
    """An L and a T, each one body of two boxes."""
    l_body = builder.add_body(xform=xform(-0.30, 0.02, 0.62, _axis_angle(1, 1, 0, 0.6)))
    builder.add_shape_box(l_body, hx=0.09, hy=0.03, hz=0.03, cfg=shape_cfg())
    builder.add_shape_box(l_body, xform=xform(0.06, 0.0, 0.07), hx=0.03, hy=0.03, hz=0.04, cfg=shape_cfg())

    t_body = builder.add_body(xform=xform(0.30, -0.02, 0.66, _axis_angle(0, 1, 1, -0.5)))
    builder.add_shape_box(t_body, hx=0.10, hy=0.03, hz=0.025, cfg=shape_cfg())
    builder.add_shape_box(t_body, xform=xform(0.0, 0.0, -0.075), hx=0.025, hy=0.03, hz=0.05, cfg=shape_cfg())


def _add_round_bodies(builder: newton.ModelBuilder) -> None:
    """Two spheres and two free capsules."""
    for x, y, z, radius in ((-0.12, -0.03, 0.80, 0.05), (0.16, 0.04, 0.95, 0.04)):
        body = builder.add_body(xform=xform(x, y, z))
        builder.add_shape_sphere(body, radius=radius, cfg=shape_cfg())
    for x, y, z, angle in ((0.02, 0.05, 1.10, 1.2), (-0.20, -0.05, 1.20, 0.4)):
        body = builder.add_body(xform=xform(x, y, z, _axis_angle(1, 0.3, 0, angle)))
        builder.add_shape_capsule(body, radius=0.03, half_height=0.07, cfg=shape_cfg())


def add_chain(builder: newton.ModelBuilder, links: int = 5, height: float = 1.40) -> None:
    """A free chain of ``links`` capsules on ball joints, horizontal along X at ``height`` [m]."""
    half = 0.06
    reach = half + RADIUS  # from the centre of a link to its joint
    # the length of a capsule is its local Z: turn it to the X of the link
    along_x = wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * math.pi))
    joints, prev = [], -1
    for i in range(links):
        link = builder.add_link(xform=xform((i - 0.5 * (links - 1)) * 2.0 * reach, 0.0, height))
        builder.add_shape_capsule(link, xform=along_x, radius=RADIUS, half_height=half, cfg=shape_cfg())
        if prev < 0:
            joints.append(builder.add_joint_free(child=link))
        else:
            joints.append(
                builder.add_joint_ball(
                    parent=prev, child=link, parent_xform=xform(reach, 0.0, 0.0), child_xform=xform(-reach, 0.0, 0.0)
                )
            )
        prev = link
    builder.add_articulation(joints)


def build_model() -> newton.Model:
    """A pyramid of boxes on the ground, and compound bodies, round bodies and a chain in the air above it."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=shape_cfg())
    _add_pyramid(builder)
    _add_compounds(builder)
    _add_round_bodies(builder)
    add_chain(builder)
    return finish(builder)


class Example(ExampleNeIO):
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        super().__init__(
            viewer,
            args,
            build_model(),
            sim_dt=1.0 / 240.0,
            camera=look_at((1.5, -1.9, 1.0), (0.0, 0.0, 0.35)),
        )

    def test_final(self) -> None:
        self.require_finite()
        height = self.state_0.body_q.numpy()[:, 2]
        speed = float(np.abs(self.state_0.body_qd.numpy()[:, :3]).max())
        gap = float(self.joint_gaps().max())
        print(
            f"After {self.frame} frames the lowest body is at {height.min():.3f} m, the fastest moves at "
            f"{speed:.3f} m/s, and the largest joint gap is {1000.0 * gap:.2f} mm."
        )
        self.require(height.min() > 0.0, f"a body is at {height.min():.3f} m, below the ground")
        self.require(gap < 0.01, f"a joint of the chain is open by {1000.0 * gap:.1f} mm")
        self.require(speed < 0.5, f"a body moves at {speed:.2f} m/s, more than 0.5 m/s")


if __name__ == "__main__":
    viewer, args = newton.examples.init(create_parser())
    newton.examples.run(Example(viewer, args), args)
