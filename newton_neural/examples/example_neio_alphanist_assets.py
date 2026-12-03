# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Drop AlphaNIST parts onto their matching fixtures in one native SolverNeIO scene.

The default scene places a round peg, a rectangular peg and a D-sub connector side by side.
Each fixture is kinematic. Each loose part starts slightly off center above its socket and falls
under gravity. The USD visual meshes and mesh colliders come from the Isaac 6.2 Factory assets.
Newton generates signed distance fields for the concave contacts on CUDA.

Run with the Newton USD importer and the interactive viewer:

    uv run --extra examples --with 'newton[importers]==1.8.0' -m newton_neural.examples neio_alphanist_assets

Select pairs with `--pairs round-12mm dsub`. To use local USD files, point `--asset-dir` at
the Factory/NIST directory. Otherwise the selected files are downloaded into the user cache.
"""

import argparse
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import newton
import newton.examples
import newton.viewer
import numpy as np
import warp as wp

from newton_neural.examples.neio_scene import ExampleNeIO, finish, look_at, xform

ASSET_URL = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Factory/NIST"
)
# Fixture, moving part, and height of the fixture origin above the table [m].
PAIRS = {
    "round-12mm": ("round_hole_12mm", "round_peg_12mm", 0.0),
    "rectangular-8mm": ("rectangular_hole_8mm", "rectangular_peg_8mm", 0.0),
    "dsub": ("dsub_socket", "dsub_plug", 0.019),
}


def asset_path(name: str, directory: Path | None) -> Path:
    """Resolve an authored USD file, caching a complete download before exposing it to other runs."""
    filename = f"{name}.usd"
    if directory is not None:
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing AlphaNIST asset: {path}")
        return path
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "newton-neural/alphanist/6.2"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / filename
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            with (
                urllib.request.urlopen(f"{ASSET_URL}/{filename}", timeout=60) as source,
                temporary.open("wb") as target,
            ):
                shutil.copyfileobj(source, target)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def add_asset(builder: newton.ModelBuilder, path: Path, position: tuple[float, float, float], *, fixed: bool) -> int:
    """Import one rigid asset with its authored colliders and mark its fixture fixed in the session layer."""
    from pxr import Usd, UsdPhysics  # noqa: PLC0415 - USD is an optional dependency.

    stage = Usd.Stage.Open(str(path))
    stage.SetEditTarget(stage.GetSessionLayer())
    (body,) = (prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI))
    UsdPhysics.RigidBodyAPI(body).CreateKinematicEnabledAttr(fixed)
    first_shape = builder.shape_count
    first_body = builder.body_count
    builder.add_usd(
        stage,
        xform=xform(*position),
        floating=not fixed,
        root_path=str(stage.GetDefaultPrim().GetPath()),
        skip_mesh_approximation=True,
        hide_collision_shapes=True,
    )
    for i in range(first_shape, builder.shape_count):
        if builder.shape_flags[i] & newton.ShapeFlags.COLLIDE_SHAPES:
            builder.shape_sdf_max_resolution[i] = 128
            builder.shape_sdf_narrow_band_range[i] = (-0.003, 0.003)
            builder.shape_margin[i] = 0.0
            builder.shape_gap[i] = 0.001
    return first_body


class Example(ExampleNeIO):
    """Release the selected parts above their matching fixtures in a single Newton world."""

    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        if not wp.get_device().is_cuda:
            raise ValueError("Select a CUDA device to build the signed distance fields for the AlphaNIST meshes.")
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        self.fixtures = []
        self.parts = []
        for i, pair in enumerate(args.pairs):
            fixture, part, height = PAIRS[pair]
            x = (i - (len(args.pairs) - 1) / 2) * 0.10
            self.fixtures.append(add_asset(builder, asset_path(fixture, args.asset_dir), (x, 0, height), fixed=True))
            self.parts.append(
                add_asset(builder, asset_path(part, args.asset_dir), (x + 0.002, 0, height + 0.04), fixed=False)
            )
        model = finish(builder)
        distance = 0.16 + 0.08 * (len(args.pairs) - 1)
        self.fixture_poses = model.body_q.numpy()[self.fixtures]
        self.touched = set()
        super().__init__(
            viewer,
            args,
            model,
            sim_dt=1 / 240,
            camera=look_at((0.3 * distance, -distance, distance * 0.7), (0, 0, 0.025)),
            solver_options={
                "compile": args.compile,
                "iterations": args.iterations,
                "initialization": args.initialization,
                "rigid_body_contact_buffer_size": 256,
            },
        )

    def test_post_step(self) -> None:
        """Track which body pairs touch while running with --test."""
        contacts = self.solver.contacts
        count = int(contacts.rigid_contact_count.numpy()[0])
        shape_body = self.model.shape_body.numpy()
        body0 = shape_body[contacts.rigid_contact_shape0.numpy()[:count]]
        body1 = shape_body[contacts.rigid_contact_shape1.numpy()[:count]]
        self.touched.update(zip(np.minimum(body0, body1), np.maximum(body0, body1), strict=True))

    def test_final(self) -> None:
        """Require finite states, fixed fixtures, and contact at every station during the drop."""
        self.require_finite()
        poses = self.state_0.body_q.numpy()
        self.require(np.allclose(poses[self.fixtures], self.fixture_poses, atol=1e-5), "a fixture moved")
        for fixture, part in zip(self.fixtures, self.parts, strict=True):
            self.require((fixture, part) in self.touched, f"{self.model.body_label[part]} missed its fixture")
        self.require(bool(np.all(poses[self.parts, 2] > -0.01)), "a part fell below the table")


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.add_argument("--pairs", nargs="+", choices=PAIRS, default=list(PAIRS), help="Assembly pairs, left to right.")
    parser.add_argument("--compile", action="store_true", help="Compile the learned updates with torch.compile.")
    parser.add_argument("--asset-dir", type=Path, help="Local Factory/NIST USD directory.")
    parser.add_argument("--iterations", type=int, default=10, help="Learned updates per physics substep.")
    parser.add_argument("--initialization", choices=("inertia-adaptive", "inertia-full"), default="inertia-adaptive")
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
