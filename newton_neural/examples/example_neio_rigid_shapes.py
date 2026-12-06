# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeIO Rigid Shapes: bodies with mesh and curved geometry fall into a pile.

The scene has 27 free bodies in three layers of nine. The geometry types alternate: a bunny (triangle mesh), a torus
(triangle mesh, not convex), a rock and an icosahedron (convex hulls), a prism with eight sides (convex hull) and a
jack (one body of three crossed capsules). The scene has no cylinder and no ellipsoid: in Newton 1.8.0 these two
shapes gain speed when they roll on the ground plane, also with SolverVBD.

Success criteria:
- After 300 frames (5 s) every pose and velocity is finite.
- No body is below the ground and no body left the scene.

Runs:
- `python -m newton_neural.examples neio_rigid_shapes`
- `python -m newton_neural.examples neio_rigid_shapes --viewer null --num-frames 300 --test`

The bunny comes from the Newton assets and needs `usd-core`.
"""

import argparse
import math

import newton
import newton.examples
import newton.usd
import newton.viewer
import numpy as np
import warp as wp

from newton_neural.examples.example_neio_rigid_pile import add_chain
from newton_neural.examples.neio_scene import ExampleNeIO, create_parser, finish, look_at, shape_cfg, xform

KINDS = ("bunny", "torus", "rock", "prism", "jack", "icosahedron")
"""Geometry types of the scene, in the order the bodies take them."""


def torus_mesh(major: float = 0.07, minor: float = 0.024, segments: int = 32, sides: int = 16) -> newton.Mesh:
    """Triangle mesh of a torus around Z with ring radius ``major`` [m] and tube radius ``minor`` [m]."""
    u = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)[:, None]
    v = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)[None, :]
    ring = major + minor * np.cos(v)
    height = np.broadcast_to(minor * np.sin(v), (segments, sides))
    vertices = np.stack([ring * np.cos(u), ring * np.sin(u), height], axis=-1)
    indices = []
    for i in range(segments):
        for j in range(sides):
            a, b = i * sides + j, ((i + 1) % segments) * sides + j
            c, d = ((i + 1) % segments) * sides + (j + 1) % sides, i * sides + (j + 1) % sides
            indices += [a, b, c, a, c, d]
    return newton.Mesh(vertices.reshape(-1, 3).astype(np.float32), np.asarray(indices, dtype=np.int32))


def hull_mesh(points: np.ndarray) -> newton.Mesh:
    """Convex hull of ``points`` [m] as a mesh."""
    return newton.Mesh(points.astype(np.float32), np.zeros(0, dtype=np.int32)).compute_convex_hull(replace=True)


def rock_mesh(rng: np.random.Generator, size: float = 0.07) -> newton.Mesh:
    """Convex hull of 24 random points, stretched along X."""
    points = rng.normal(size=(24, 3))
    points *= size * rng.uniform(0.7, 1.0, size=(24, 1)) / np.linalg.norm(points, axis=1, keepdims=True)
    return hull_mesh(points * np.array([1.3, 1.0, 0.8]))


def icosahedron_mesh(size: float = 0.065) -> newton.Mesh:
    """Convex hull of the twelve corners of an icosahedron with circumradius ``size`` [m]."""
    g = 0.5 * (1.0 + math.sqrt(5.0))
    corners = [(0, s1, s2 * g) for s1 in (-1, 1) for s2 in (-1, 1)]
    points = np.array([p[k:] + p[:k] for p in corners for k in range(3)], dtype=float)
    return hull_mesh(points * size / math.sqrt(1.0 + g * g))


def prism_mesh(radius: float = 0.05, half_height: float = 0.06, sides: int = 8) -> newton.Mesh:
    """Convex hull of a prism around Z with ``sides`` sides."""
    angle = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ring = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)
    points = [(x, y, z) for x, y in ring for z in (-half_height, half_height)]
    return hull_mesh(np.asarray(points))


def bunny_mesh() -> tuple[newton.Mesh, wp.transform, float]:
    """The bunny of the Newton assets, the transform that puts it upright on its centre, and its scale."""
    from pxr import Usd  # noqa: PLC0415

    stage = Usd.Stage.Open(newton.examples.get_asset("bunny.usd"))
    mesh = newton.usd.get_mesh(stage.GetPrimAtPath("/root/bunny"))
    scale = 0.1  # the asset is 1.6 m high
    upright = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * math.pi)  # the asset has Y up
    centre = scale * 0.5 * (np.min(mesh.vertices, axis=0) + np.max(mesh.vertices, axis=0))
    offset = -wp.quat_rotate(upright, wp.vec3(*centre))
    return mesh, wp.transform(offset, upright), scale


def build_model(count: int = 27, chain_links: int = 0) -> newton.Model:
    """``count`` free bodies above the ground in layers of nine; the geometry types alternate. With ``chain_links``
    a chain of that many capsules on ball joints falls on the bodies."""
    rng = np.random.default_rng(7)
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=shape_cfg())
    bunny, bunny_xform, bunny_scale = bunny_mesh()
    torus, icosahedron, prism = torus_mesh(), icosahedron_mesh(), prism_mesh()

    for index in range(1, count + 1):
        layer, ix, iy = (index - 1) // 9, (index - 1) % 9 // 3, (index - 1) % 3
        kind = KINDS[(index - 1) % len(KINDS)]
        x, y = 0.2 * (ix - 1) + rng.uniform(-0.03, 0.03), 0.2 * (iy - 1) + rng.uniform(-0.03, 0.03)
        axis = wp.normalize(wp.vec3(*rng.normal(size=3)))
        turn = wp.quat_from_axis_angle(axis, rng.uniform(0.0, math.pi))
        body = builder.add_body(xform=xform(x, y, 0.18 + 0.3 * layer, turn), label=f"{kind}_{index}")
        if kind == "bunny":
            scale = (bunny_scale, bunny_scale, bunny_scale)
            builder.add_shape_mesh(body, xform=bunny_xform, mesh=bunny, scale=scale, cfg=shape_cfg())
        elif kind == "torus":
            builder.add_shape_mesh(body, mesh=torus, cfg=shape_cfg())
        elif kind == "rock":
            builder.add_shape_convex_hull(body, mesh=rock_mesh(rng), cfg=shape_cfg())
        elif kind == "icosahedron":
            builder.add_shape_convex_hull(body, mesh=icosahedron, cfg=shape_cfg())
        elif kind == "prism":
            builder.add_shape_convex_hull(body, mesh=prism, cfg=shape_cfg())
        else:  # a jack: three capsules along X, Y and Z
            for axis in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), None):
                turn = None if axis is None else wp.quat_from_axis_angle(wp.vec3(*axis), 0.5 * math.pi)
                arm = xform(0.0, 0.0, 0.0, turn)
                builder.add_shape_capsule(body, xform=arm, radius=0.018, half_height=0.055, cfg=shape_cfg())
    if chain_links:
        add_chain(builder, chain_links, height=0.18 + 0.3 * ((count - 1) // 9 + 1))
    return finish(builder)


class Example(ExampleNeIO):
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        super().__init__(
            viewer,
            args,
            build_model(getattr(args, "count", 27), getattr(args, "chain_links", 0)),
            sim_dt=1.0 / 240.0,
            camera=look_at((1.3, -1.5, 0.9), (0.0, 0.0, 0.2)),
            # a mesh body has many more contacts than a box: the default of 64 per body overflows
            solver_options={"rigid_body_contact_buffer_size": 1024},
        )

    def test_final(self) -> None:
        self.require_finite()
        position = self.state_0.body_q.numpy()[:, :3]
        speed = float(np.abs(self.state_0.body_qd.numpy()[:, :3]).max())
        reach = float(np.abs(position[:, :2]).max())
        print(
            f"After {self.frame} frames the body centres are between {position[:, 2].min():.3f} m and "
            f"{position[:, 2].max():.3f} m high, the farthest is {reach:.2f} m from the centre, and the fastest "
            f"moves at {speed:.3f} m/s."
        )
        self.require(position[:, 2].min() > 0.0, f"a body is at {position[:, 2].min():.3f} m, below the ground")
        self.require(reach < 3.0, f"a body is {reach:.1f} m from the centre of the scene")


if __name__ == "__main__":
    viewer, args = newton.examples.init(create_parser())
    newton.examples.run(Example(viewer, args), args)
