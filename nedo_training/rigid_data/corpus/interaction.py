# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Read the PI-1000 cache without loading referenced assets or running upstream scripts."""

import csv
import hashlib
import json

import numpy as np

FAMILIES = ("pi_billiards", "pi_dominoes")


def runs(root, name):
    with (root / "manifest.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["family"] == name.removeprefix("pi_")]
    if not rows or len({r["layout_sha256"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated PI layouts")
    return sorted(rows, key=lambda row: row["run"])


def populate(scene, root, row):
    from pxr import Gf, Sdf

    folder = (root / row["folder"]).resolve()
    path = (folder / (row["run"] + ".usda")).resolve()
    static = (folder / (row["camera"] + "_static.json")).resolve()
    if not path.is_relative_to(root.resolve()) or not static.is_relative_to(root.resolve()):
        raise ValueError("PI file outside cache")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["usda_sha256"]:
        raise ValueError(f"Bad PI checksum for {path}")
    layer = Sdf.Layer.OpenAsAnonymous(str(path))
    for side in "NSEW" if scene.name == "pi_billiards" else "":
        attrs = layer.GetPrimAtPath("/World/Bumper_" + side).attributes
        height, width, length = attrs["xformOp:scale"].default
        size = (length, width, height) if side in "NS" else (width, length, height)
        scene.geom(scene.world, np.array(size) / 2, attrs["xformOp:translate"].default)
    for obj in json.loads(static.read_text())["objects"]:
        attrs = layer.GetPrimAtPath(obj["prim_path"]).attributes
        scale = np.asarray(attrs["xformOp:scale"].default)
        spin = np.deg2rad(np.array(attrs["physics:angularVelocity"].default, dtype=float))
        orientation = attrs["xformOp:orient"].default.GetNormalized()
        velocity = np.r_[attrs["physics:velocity"].default, orientation.GetInverse().Transform(Gf.Vec3f(*spin))]
        body = scene.body(attrs["xformOp:translate"].default, velocity=velocity)
        quat = (orientation.GetReal(), *orientation.GetImaginary())
        body.set("quat", " ".join(map(str, quat)))
        props = obj["properties"]
        if obj["prim_path"].startswith("/World/Domino_"):
            points = np.asarray(attrs["points"].default) * scale
            size = np.max(points, axis=0)
            if not np.allclose(np.abs(points), size):
                raise ValueError("Expected centered box vertices")
            kind = "box"
        elif attrs["physics:approximation"].default == "boundingSphere" and np.allclose(scale, scale[0]):
            kind, size = "sphere", (scale[0] / 2,)
        else:
            raise ValueError(obj["prim_path"])
        scene.geom(body, size, kind=kind, mass=float(props["mass"]), mu=float(props["dynamic_friction"]))
    if scene.count != int(row["bodies"]):
        raise ValueError(row["run"])
