# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Publish the paired glove meshes as a standalone Blender asset library."""

import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

sys.path.insert(0, str(Path(__file__).parent))
from atelier import Z, ball, camera, disc, mat, studio
from onyx import locate, shell
from scrub_latex import deform, materials, shell_mesh
from wash_glove import forearm_frame, mount

root = Path(os.environ["RUN"])
dest = Path(os.environ.get("ASSET_DIR", root))
with np.load(root / "glove.npz") as archive:
    data = dict(archive)
sc = studio(0.4)
sc.render.resolution_x = int(os.getenv("WIDTH", "1920"))
sc.render.resolution_y = sc.render.resolution_x * 7 // 8
sc.cycles.samples = int(os.getenv("SPP", "48"))
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
devices = prefs.get_devices_for_type("OPTIX")
for d in devices:
    d.use = d.type == "OPTIX"
if any(d.use for d in devices):
    sc.cycles.device = "GPU"
floor = next(o for o in sc.objects if o.type == "MESH")
floor.data.materials[0] = mat("Slate", "274A51", 0, 0.66)
sc.view_settings.exposure = -1.12
mats = materials()


def inspect_grip(i):

    # Express the recorded mesh and shaft in one rigid frame for all views.
    with np.load(root / "sim.npz") as sim:
        hand = sim["hand"]
        _, elbow, wrist = mount(hand, sim["axis"])
        arm = forearm_frame(elbow, wrist)
        fore = None
        q = sim["body"][i]
        rot = np.array(Quaternion(np.roll(q[3:], 1)).to_matrix())
        skin = sim["pos"][i, int(sim["n"]) : int(sim["first"])]
        obj = shell_mesh(data, mats)
        # The same topology, drawn at rest and at two stages of the grasp.
        sc.render.resolution_y = sc.render.resolution_x * 3 // 4
        series = {"Flat": data["flat"]}
        for name, frame in [("Extended", 229), ("Flexed", 354)]:
            v = sim["pos"][frame, int(sim["n"]) : int(sim["first"])]
            series[name] = v - sim["hand"][frame]
        for name, vertices in series.items():
            deform(obj, vertices)
            obj.rotation_euler = (np.pi / 2.0, 0, 0)
            obj.location.z = -vertices[:, 1].min() + 0.002
            if name != "Flat":
                if fore is None:
                    fore = shell("Forearm R", np.zeros(3), 0.288 * Z, 0.051, None)
                sample = 229 if name == "Extended" else 354
                view = np.array(obj.rotation_euler.to_matrix())
                obj.location.z = 0.132
                locate(
                    fore,
                    obj.location[:] + view @ (elbow[sample] - hand[sample]),
                    view @ arm[sample],
                )
            aim = np.array([-0.066, 0.0, obj.location.z + np.mean(vertices[:, 1])])
            sc.camera = camera(name, aim, aim + np.array([0.03, -0.31, 0.91]), 83)
            sc.render.filepath = str(dest / (name + ".png"))
            bpy.ops.render.render(write_still=True)
        obj.rotation_euler = (0, 0, 0)
        deform(obj, (skin - q[:3]) @ rot)
        obj.location.z = 0.10
        locate(fore, obj.location[:] + rot.T @ (elbow[i] - q[:3]), rot.T @ arm[i])
        ivory = mat("Enamel", "F8F5EC", 0, 0.28)
        disc([0, 0, 0.126], 0.012, 0.392, ivory, axis=Z)
        ball([0, 0, 0.322], [0.012, 0.012, 0.01], ivory)
        disc([0, 0, 0.311], 0.0122, 0.006, mat("Lagoon", "058E91", 0.22, 0.28), axis=Z)
        target = np.array([-0.031, 0, 0.10 + float(sim["grip"]) + 0.010])
        sc.render.resolution_y = sc.render.resolution_x * 3 // 4
        for name, eye in (
            ("Palm", [0.242, 0.458, 0.105]),
            ("Back", [0.24, -0.464, 0.14]),
            ("Thumb", [0.033, -0.18, 0.49]),
        ):
            sc.camera = camera(name, target, target + eye, 79)
            sc.render.filepath = str(dest / (name + ".png"))
            bpy.ops.render.render(write_still=True)


if "INSPECT_FRAME" in os.environ:
    inspect_grip(int(os.environ["INSPECT_FRAME"]))
    sys.exit(0)

pair = bpy.data.collections.new("Long cuff | utility gloves")
sc.collection.children.link(pair)
sc.unit_settings.system = "METRIC"
sc.unit_settings.length_unit = "MILLIMETERS"
for left in (True, False):
    obj = shell_mesh(data, mats, left=left)
    if left:
        deform(obj, data["open"] * [1.0, -1.0, 1.0])
    if not left:
        obj.shape_key_add(name="Grasp")
        flat = obj.shape_key_add(name="Unworn | membrane rest")
        flat.data.foreach_set("co", data["flat"].astype("f").ravel())
    # Local X is the finger direction, local Z runs across the knuckles.
    frame = (
        Matrix.Rotation(-0.075 if left else 0.11, 3, "Z")
        @ Matrix.Rotation(1.57079633, 3, "Z")
        @ Matrix.Rotation(-1.46 if left else -1.05, 3, "X")
    )
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = frame.to_quaternion()
    obj.location = ((-0.102 if left else 0.103), 0.087, 0.10)
    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    obj.location.z += 0.0002 - min((ev.matrix_world @ v.co).z for v in ev.data.vertices)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    pair.objects.link(obj)
    obj.asset_mark()
    obj.asset_data.description = "Open cuff, five fingers, dipped latex with raised palm grip. " + (
        "Relaxed left hand." if left else "Right hand sized for a 24 mm handle."
    )
    for tag in ("Cleaning", "Rubber", "Glove"):
        obj.asset_data.tags.new(tag)
    obj.asset_generate_preview()
pair.asset_mark()
sc.camera = camera("Pair", (0, -0.002, 0.06), (0.013, -0.37, 1.05), 76)
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active
            view.region_3d.view_perspective = "CAMERA"
            view.region_3d.view_camera_zoom = 5
            view.overlay.show_overlays = False
            view.shading.color_type = "MATERIAL"
            view.shading.show_cavity = True
sc.render.filepath = "//Marigold.png"
bpy.ops.wm.save_as_mainfile(filepath=str(dest / "Marigold.blend"), compress=True)
sc.render.filepath = str(dest / "Marigold.png")
bpy.ops.render.render(write_still=True)
