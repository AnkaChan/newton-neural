# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Blender Cycles. Fixed bathroom and bowl cameras share one measured timeline."""

import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))
from atelier import (
    TAU,
    O,
    X,
    Y,
    Z,
    ball,
    block,
    camera,
    disc,
    empty,
    mat,
    mesh,
    rod,
    sections,
    steel,
    studio,
    unit,
)
from onyx import chassis, joint, shell
from scrub_latex import deform, materials, shell_mesh

root = Path(os.environ["RUN"])
cache = np.load(root / "sim.npz")
assert int(cache["fps"]) == 60
pos, body, hand, axis = [cache[k] for k in ("pos", "body", "hand", "axis")]
lid = np.load(root / "lid.npz")
lid_angle = lid["angle"]
lid_body = lid["body"]
palm_l, wrist_l, shell_l, skin_l = [lid[k] for k in ("palm", "wrist", "arm", "pos")]
assert len(skin_l) == len(lid_body) == len(hand)
scrub_at = round(float(cache["start"]) * 60)
sc = studio(1.05)
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
devices = prefs.get_devices_for_type("OPTIX")
for d in devices:
    d.use = d.type == "OPTIX"
if any(d.use for d in devices):
    sc.cycles.device = "GPU"
    sc.cycles.denoiser = "OPTIX"
sc.cycles.samples = int(os.getenv("SPP", "14"))
sc.cycles.max_bounces = 5
sc.cycles.transmission_bounces = 4
sc.render.resolution_x = int(os.getenv("WIDTH", "1280"))
sc.render.resolution_y = sc.render.resolution_x * 9 // 16
sc.render.image_settings.compression = 8
sc.view_settings.exposure = -0.79
sc.view_settings.look = "AgX - High Contrast"
for ob in sc.objects:
    if ob.type == "LIGHT":
        ob.data.energy *= 0.63
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.38


def window(p, aim, w, h, power, color):
    data = bpy.data.lights.new("Skylight", "AREA")
    data.shape = "RECTANGLE"
    data.size = w
    data.size_y = h
    data.energy = power
    data.color = color
    obj = bpy.data.objects.new("Skylight", data)
    bpy.context.collection.objects.link(obj)
    obj.location = p
    obj.rotation_euler = (Vector(aim) - Vector(p)).to_track_quat("-Z", "Y").to_euler()


window((-0.91, 0.55, 1.52), (-0.32, 0, 0.49), 0.8, 0.69, 74.0, (1.0, 0.90, 0.76))
window((-0.31, 0.59, 1.22), (0, 0, 0.333), 0.44, 0.09, 9.0, (0.79, 0.94, 1.0))
window((-0.29, 0.54, 1.39), (0, 0, 0.333), 0.44, 0.09, 9.0, (0.79, 0.94, 1.0))
window((0.5, -1.1, 1.55), (-0.1, 0, 0.5), 1.0, 1.4, 29.0, (0.84, 0.92, 1.0))

for obj in sc.objects:
    if obj.type == "LIGHT" and obj.name.startswith("Softbox"):
        obj.data.shape = "RECTANGLE"
        obj.data.size_y = obj.data.size
        obj.data.size *= 0.12
        obj.data.energy *= 0.47
window((0.5, -1.7, 1.08), (-0.52, 0, 0.7), 0.12, 1.2, 12.0, (0.87, 0.93, 1.0))
rng = np.random.default_rng(42)
cer = mat("Glazed ceramic", "FCFBF6", 0, 0.19)
seat = mat("Enamel", "F8F5EC", 0, 0.28)
dark = mat("Bakelite", "191F26", 0.18, 0.32)
gold = mat("Brushed brass", "D7A36A", 0.82, 0.33)
aqua = mat("Lagoon", "058E91", 0.22, 0.28)
bristle = mat("Nylon tufts", "FDFAEE", 0, 0.32)
liquid = mat("Clear rinse", "C3ECFA", 0, 0.036)
p = liquid.node_tree.nodes["Principled BSDF"]
p.inputs["Transmission Weight"].default_value = 0.982
p.inputs["IOR"].default_value = 1.333


def finish(m, col, scale=8, strength=0.12, depth=0.001, stretch=(1, 1, 1)):
    tree = m.node_tree
    nodes = tree.nodes

    def link(a, b):
        tree.links.new(a, b)

    noise = nodes.new("ShaderNodeTexNoise")
    coord = nodes.new("ShaderNodeTexCoord")
    mul = nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    link(coord.outputs["Object"], mul.inputs[0])
    mul.inputs[1].default_value = stretch
    link(mul.outputs[0], noise.inputs[0])
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 4.0
    bs = nodes["Principled BSDF"]
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = bs.inputs["Base Color"].default_value
    ramp.color_ramp.elements[1].color = (
        *[(k / 255) ** 2.2 for k in bytes.fromhex(col)],
        1.0,
    )
    link(noise.outputs[0], ramp.inputs[0])
    link(ramp.outputs[0], bs.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = depth
    link(noise.outputs[0], bump.inputs["Height"])
    link(bump.outputs[0], bs.inputs["Normal"])
    return m


def locate(ob, p, rot):
    ob.location = p
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Matrix(rot).to_quaternion()


def basis(z):
    z = unit(z)
    x = unit(np.cross(Y if abs(z[1]) < 0.98 else X, z))
    return np.column_stack([x, np.cross(z, x), z])


def lathe(profile, m, parent=None, closed=False, n=72):
    a = np.arange(n) * TAU / n
    rings = [np.stack([cx + rx * np.cos(a), ry * np.sin(a), z + 0 * a], 1) for z, rx, ry, cx in profile]
    return sections(m.name, rings, m, parent, not closed, True, closed)


def ceramic():
    bowl = lathe(
        [
            (0, 0.145, 0.116, 0.05),
            (0.005, 0.151, 0.12, 0.05),
            (0.014, 0.152, 0.12, 0.05),
            (0.022, 0.148, 0.118, 0.05),
            (0.042, 0.137, 0.108, 0.05),
            (0.128, 0.119, 0.093, 0.05),
            (0.169, 0.117, 0.094, 0.044),
            (0.191, 0.126, 0.101, 0.038),
            (0.207, 0.142, 0.112, 0.028),
            (0.236, 0.167, 0.137, 0.012),
            (0.27, 0.183, 0.154, 0.006),
            (0.315, 0.199, 0.165, 0),
            (0.38, 0.213, 0.177, 0),
            (0.393, 0.218, 0.181, 0),
            (0.408, 0.218, 0.181, 0),
            (0.416, 0.213, 0.176, 0),
            (0.418, 0.205, 0.168, 0),
            (0.418, 0.168, 0.141, 0),
            (0.414, 0.159, 0.1336, 0),
            (0.406, 0.154, 0.1293, 0),
            (0.395, 0.1478, 0.1242, 0),
            (0.245, 0.0608, 0.0511, 0),
            (0.235, 0.055, 0.0462, 0),
            (0.235, 0.001, 0.001, 0),
        ],
        cer,
    )
    block((0.258, 0, 0.285), (0.258, 0.24, 0.276), cer, 0.04)
    tank = block((0.359, 0, 0.595), (0.168, 0.389, 0.345), cer, 0.034)
    trim = block((0.357, 0, 0.767), (0.178, 0.401, 0.012), dark, 0.005)
    cap = block((0.357, 0, 0.78), (0.188, 0.41, 0.026), cer, 0.012)
    block([0.272, 0, 0.21], [0.16, 0.17, 0.41], cer, 0.043)
    disc([0.365, 0, 0.794], 0.035, 0.004, steel, axis=Z)
    disc([0.365, 0, 0.796], 0.031, 0.003, dark, axis=Z)
    disc([0.365, 0, 0.798], 0.029, 0.002, steel, axis=Z)
    block((0.365, 0, 0.799), (0.002, 0.057, 0.001), dark)
    for side in (-1, 1):
        disc([0.158, side * 0.083, 0.435], 0.014, 0.043, steel, axis=Z)
        disc([0.158, side * 0.083, 0.460], 0.011, 0.065, steel)
    parts = []
    hinges = empty("Moving hinge arms")
    for side in (-1, 1):
        block([0.023, side * 0.083, -0.0165], [0.045, 0.027, 0.049], seat, 0.006, hinges)
    for k in range(2):
        obj = empty("Raised lid" if k else "Raised seat")
        parts.append(obj)
        if k:
            lathe(
                [
                    (-0.009, 0.209, 0.181, 0.194),
                    (-0.003, 0.215, 0.187, 0.194),
                    (0.008, 0.215, 0.187, 0.194),
                    (0.014, 0.210, 0.183, 0.194),
                ],
                seat,
                obj,
            )
        else:
            lathe(
                [
                    (-0.012, 0.207, 0.180, 0.19),
                    (-0.007, 0.212, 0.185, 0.19),
                    (0.006, 0.212, 0.185, 0.19),
                    (0.013, 0.206, 0.180, 0.19),
                    (0.013, 0.142, 0.12, 0.19),
                    (0.006, 0.135, 0.112, 0.19),
                    (-0.005, 0.135, 0.112, 0.19),
                    (-0.012, 0.141, 0.118, 0.19),
                ],
                seat,
                obj,
                True,
            )
            for s in [-1, 1]:
                for t in [0.083, 0.306]:
                    foot = lathe(
                        [
                            (h, r, r, t)
                            for h, r in [
                                (0.012, 0.012),
                                (0.014, 0.012),
                                (0.018, 0.011),
                                (0.038, 0.0095),
                                (0.041, 0.009),
                                (0.042, 0.008),
                            ]
                        ],
                        seat,
                        obj,
                        n=32,
                    )
                    foot.location.y = s * 0.109

    # Both pieces share one revolute joint on a common hinge shaft.
    def update_lid(i):
        q = lid_body[i]
        frame = np.array(Quaternion(np.roll(q[3:], 1)).to_matrix()) @ np.diag([-1, 1, -1])
        locate(hinges, q[:3], frame)
        for k, obj in enumerate(parts):
            locate(obj, q[:3] - 0.033 * k * frame[:, 2], frame)

    update_lid(lid_angle.argmax())
    a, b = -np.cos(lid_angle.max()), np.sin(lid_angle.max())
    # Bounding planes of the actual meshes, including seat bumpers and tank cap.
    bpy.context.view_layer.update()

    def vertices(objects):
        return np.array([ob.matrix_world @ v.co for ob in objects for v in ob.data.vertices])

    back = vertices([tank, trim, cap])
    ring = vertices(bpy.data.objects["Raised seat"].children)
    cover = vertices(bpy.data.objects["Raised lid"].children)
    normal = np.array([b, 0, -a])
    margins = {
        "lid_to_tank_x_mm": 1000 * (back[:, 0].min() - cover[:, 0].max()),
        "seat_to_lid_normal_mm": 1000 * ((cover @ normal).min() - (ring @ normal).max()),
    }
    assert min(margins.values()) > 0, margins
    print(margins)
    if os.getenv("CHECK_LID"):

        def tree(obj, transform):
            verts = [transform @ v.co for v in obj.data.vertices]
            return BVHTree.FromPolygons(verts, [f.vertices[:] for f in obj.data.polygons])

        bowl_tree = tree(bowl, bowl.matrix_world)
        pieces = [
            (
                obj.name,
                tree(obj, Matrix.Translation((0, 0, -0.033 * k)) @ obj.matrix_local),
            )
            for k, part in enumerate(parts)
            for obj in part.children
        ]
        tris = lid["skin_tri"].tolist()
        hits = []

        def check_surface(i, p, q, faces):
            frame = np.array(Quaternion(np.roll(q[3:], 1)).to_matrix()) @ np.diag([-1, 1, -1])
            local = (p - q[:3]) @ frame

            def surface(verts):
                return BVHTree.FromPolygons(verts.tolist(), faces, all_triangles=True)

            if p[:, 2].min() <= 0.419 and surface(p).overlap(bowl_tree):
                hits.append((i, "bowl"))
            if local[:, 2].min() <= 0.043 and local[:, 2].max() >= -0.043:
                glove_tree = surface(local)
                for name, target in pieces:
                    if glove_tree.overlap(target):
                        hits.append((i, name))

        for i, (p, q) in enumerate(zip(skin_l, lid_body, strict=True)):
            check_surface(i, p, q, tris)
        # Also test the subdivided, solidified render mesh during the lift.
        with np.load(root / "glove.npz") as archive:
            latex = shell_mesh(dict(archive), materials(), left=True)
        sampled = sorted({*range(0, 241, 6), int(lid["force"].argmax())})
        faces = None
        for i in sampled:
            deform(latex, skin_l[i])
            ev = latex.evaluated_get(bpy.context.evaluated_depsgraph_get())
            points = np.empty(3 * len(ev.data.vertices), "f")
            ev.data.vertices.foreach_get("co", points)
            if faces is None:
                ev.data.calc_loop_triangles()
                faces = [face.vertices[:] for face in ev.data.loop_triangles]
            check_surface(i, points.reshape(-1, 3), lid_body[i], faces)
        margins["left_subdivision_samples"] = len(sampled)
        print("Left glove hits", hits, flush=True)
        assert not hits
        margins["left_glove_frames_checked"] = len(skin_l)
        margins["left_glove_hits"] = len(hits)
        (root / "lid_check.json").write_text(json.dumps(margins, indent=2))
        sys.exit(0)
    return update_lid


def rack():
    # Dry, hollow ceramic cylinder. The splash guard rests on the rolled rim.
    cup = empty("Dry brush cup", [-0.075, -0.314, 0])
    disc([0, 0, 0.005], 0.083, 0.010, dark, cup, Z)
    bisque = mat("Satin stoneware", "E9E5DE", 0, 0.43)
    lathe(
        [
            (h, r, r, 0.0)
            for h, r in [
                (0.009, 0.078),
                (0.009, 0.082),
                (0.011, 0.087),
                (0.014, 0.090),
                (0.020, 0.092),
                (0.026, 0.092),
                (0.375, 0.094),
                (0.387, 0.094),
                (0.390, 0.093),
                (0.392, 0.090),
                (0.392, 0.088),
                (0.390, 0.085),
                (0.387, 0.084),
                (0.035, 0.084),
                (0.027, 0.081),
                (0.023, 0.076),
                (0.022, 0.001),
            ]
        ],
        bisque,
        cup,
        n=112,
    )
    disc([0, 0, 0.028], 0.0925, 0.004, steel, cup, Z)
    disc([0, 0, 0.036], 0.0925, 0.002, steel, cup, Z)


def interior():
    wood = finish(mat("Oiled oak", "784428", 0, 0.43), "E1A266", 4, 0.13, 0.001, (1, 36, 5))
    stone = finish(mat("Limestone", "988A7A", 0, 0.65), "F0E7D6", 9, 0.2, 0.002)
    plaster = finish(mat("Lime wash", "B6BCAD", 0, 0.86), "E4DCC3", 3, 0.11, 0.0015)
    grout = mat("Grout", "BAC3B8", 0, 0.65)
    block([0, 0.731, 0.054], [9, 0.082, 0.102], seat, 0.008)
    block([0, 0.825, 1], [9, 0.06, 2.4], plaster)
    block([0, 0.797, 0.455], [9, 0.03, 0.91], grout)
    tile = [
        finish(mat("Celadon", c, 0, 0.24), "ACBFB2", 12, 0.175, 0.002)
        for c in ["487569", "628F83", "658276", "76968A", "46796F"]
    ]
    for i in range(-26, 18):
        for j in range(3):
            block(
                [0.133 * i, 0.774, 0.15 + 0.30 * j],
                [0.131, 0.019, 0.298],
                rng.choice(tile),
                0.0025,
            )
    block([0, 0.768, 0.916], [9, 0.054, 0.032], wood, 0.004)
    for x in range(-4, 4):
        for y in range(-3, 2):
            block([x * 0.576, 0.45 * y, 0.001], [0.573, 0.447, 0.006], stone, 0.0015)
    block([-0.875, 0.767, 1.398], [1.192, 0.076, 0.892], wood, 0.008)
    sun = mat("Morning", "FFF8D6")
    bs = sun.node_tree.nodes["Principled BSDF"]
    bs.inputs["Emission Color"].default_value = (1, 0.945, 0.80, 1)
    bs.inputs["Emission Strength"].default_value = 2.75
    block([-0.875, 0.719, 1.398], [1.144, 0.032, 0.842], sun, 0.002)
    for z in [1.046, 1.219, 1.392, 1.565, 1.738]:
        block([-0.875, 0.684, z], [1.15, 0.043, 0.012], seat, 0.003)
    block([-1.06, 0.693, 1.398], [0.024, 0.045, 0.84], seat, 0.003)
    block([-0.875, 0.676, 0.957], [1.286, 0.205, 0.042], wood, 0.006)
    # Towel rail and folded cotton.
    for x in [-0.11, 0.50]:
        disc([x, 0.744, 1.29], 0.028, 0.04, gold)
        rod([x, 0.732, 1.29], [x, 0.657, 1.29], 0.01, gold)
    rod([-0.135, 0.657, 1.29], [0.525, 0.657, 1.29], 0.011, gold)
    for x, c in [(0.012, "C1B097"), (0.275, "63837B")]:
        cotton = finish(mat("Cotton", c, 0, 0.9), "F8EFDC", 270, 0.35, 0.002)
        for k in range(2):
            m = empty("Towel")
            locate(m, [x, 0.65, 0.0], np.eye(3))
            block([0, k * 0.038, 1.08], [0.228, 0.032, 0.455], cotton, 0.015, m)
            for h in [0.872, 0.879, 0.906]:
                block([0, k * 0.038 - 0.016, h], [0.226, 0.002, 0.003], seat, 0.001, m)
    # A ribbed walnut vanity and a stone counter.
    block([0.879, 0.20, 0.423], [0.66, 0.94, 0.84], wood, 0.015)
    for j in range(30):
        block([0.556, 0.672 - j * 0.032, 0.44], [0.042, 0.029, 0.753], wood, 0.01)
    for j in range(25):
        block([0.569 + j * 0.026, -0.275, 0.423], [0.023, 0.018, 0.784], wood, 0.006)
    rod([0.72, -0.303, 0.727], [0.933, -0.303, 0.727], 0.01, gold)
    for x in [0.75, 0.903]:
        rod([x, -0.303, 0.727], [x, -0.25, 0.727], 0.008, gold)
    block([0.871, 0.20, 0.858], [0.717, 1.0, 0.048], stone, 0.01)
    for x, y, z, s in [(-1.236, 0.636, 0.98, 0.89), (0.718, 0.474, 0.884, 1.05)]:
        pot = empty("Pothos")
        pot.location = x, y, z
        pot.scale = (s, s, s)
        lathe(
            [
                (0, 0.064, 0.064, 0),
                (0.12, 0.088, 0.088, 0),
                (0.129, 0.085, 0.085, 0),
                (0.129, 0.079, 0.079, 0),
                (0.114, 0.077, 0.077, 0),
            ],
            mat("Red clay", "BC6842", 0, 0.68),
            pot,
        )
        disc([0, 0, 0.12], 0.079, 0.004, dark, pot, Z)
        for j in range(35):
            a = 2.4 * j
            leaf = rng.choice([mat("Jade", "41664C", 0, 0.44), mat("New leaf", "839442", 0, 0.42)])
            d = np.cos(a) * X + np.sin(a) * Y
            c = Z * rng.uniform(0.13, 0.25) + d * rng.uniform(0.055, 0.175)
            rod(0.117 * Z, c, 0.002, leaf, pot)
            ob = ball(c, [0.039, 0.004, 0.091], leaf, pot)
            ob.data.transform(Matrix.Translation(-Vector(c)))
            locate(
                ob,
                c,
                basis(d + rng.uniform(-0.6, 1.4) * Z)
                @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.0]]),
            )
            for v in ob.data.vertices:
                v.co.y += 0.011 * (v.co.x / 0.039) ** 2 - 0.032 * (v.co.z / 0.091) ** 2
    for j in range(2):
        x = 0.675 + j * 0.118
        disc([x, -0.035, 0.973], 0.041, 0.175, aqua if j else seat, axis=Z)
        disc([x, -0.035, 1.068], 0.022, 0.03, gold, axis=Z)
        rod([x, -0.035, 1.087], [x - 0.05, -0.035, 1.087], 0.006, gold)
    matting = finish(mat("Cotton mat", "8F6651", 0, 0.89), "DEB387", 265, 0.37, 0.004)
    block([-0.693, -0.067, 0.011], [1.013, 0.804, 0.016], matting, 0.007)
    for s in [-1, 1]:
        for a, w in [(0.365, 0.019), (0.342, 0.006), (0.322, 0.004)]:
            block([-0.693, s * a - 0.067, 0.019], [1.0, w, 0.001], seat, 0.0004)


def elbow(a, b, pole, L1, L2):
    d = np.linalg.norm(b - a)
    assert abs(L1 - L2) < d < L1 + L2, (a, b, d)
    e = (b - a) / d
    l = (L1**2 - L2**2 + d * d) / (2 * d)
    return a + l * e + np.sqrt(L1**2 - l * l) * unit(pole - e * np.dot(e, pole))


def robot():
    root, pelvis, chest, head, _rest = chassis()
    upper_length = 0.317
    fore_length = 0.288
    wrist_local = np.array([-0.087, -0.018, 0.0])

    left_upper = shell("Upper L", O, upper_length * Z, 0.055, root)
    left_fore = shell("Forearm L", O, fore_length * Z, 0.051, root)
    left_hinge = empty("Elbow L", parent=root)
    joint(O, 0.046, left_hinge)
    upper = shell("Upper R", O, upper_length * Z, 0.055, root)
    fore = shell("Forearm R", O, fore_length * Z, 0.051, root)
    hinge = empty("Elbow R", parent=root)
    joint(O, 0.046, hinge)
    with np.load(Path(os.environ["RUN"]) / "glove.npz") as archive:
        data = dict(archive)
    mats = materials()
    glove = shell_mesh(data, mats, root)
    offhand = shell_mesh(data, mats, root, True)
    glove_state = pos[:, int(cache["n"]) : int(cache["first"])]

    def update_skin(obj, p, i):
        if os.getenv("MODEL"):
            if i == 0:
                obj.shape_key_add(name="Basis")
            key = obj.shape_key_add(name=str(i + 1), from_mix=False)
            key.data.foreach_set("co", p.astype("f").ravel())
            for j in (-1, 0, 1):
                key.value = float(j == 0)
                key.keyframe_insert(data_path="value", frame=i + 1 + j)
        else:
            deform(obj, p)

    def update(i):
        u = hand[i]
        frame = basis(axis[i])
        wrist = u + frame @ wrist_local
        # Shift the upper body over the bowl as the commanded wrist lowers.
        pitch = 0.398 + 0.137 * np.clip((0.782 - u[2]) / 0.207, 0.0, 1.0) + 0.24 * (u[0] + 0.14)
        rot = basis(np.array([np.sin(pitch), 0, np.cos(pitch)]))
        locate(chest, pelvis, rot)
        neck = pelvis + 0.561 * rot[:, 2]
        right = pelvis + 0.411 * rot[:, 2] - 0.184 * Y
        left = right + 0.368 * Y

        origin_l = palm_l[i]
        le = wrist_l[i] - fore_length * shell_l[i, :, 2]
        locate(left_upper, left, basis(le - left))
        locate(left_fore, le, shell_l[i])
        left_hinge.location = le
        e = elbow(right, wrist, np.array([-0.60, -0.48, -1.0]), upper_length, fore_length)
        locate(upper, right, basis(e - right))
        locate(fore, e, basis(wrist - e))
        hinge.location = e
        pivot = unit(np.cross(right - e, wrist - e))
        if pivot[1] < 0:
            pivot = -pivot
        hinge.rotation_mode = "QUATERNION"
        hinge.rotation_quaternion = Vector(Y).rotation_difference(Vector(pivot))
        update_skin(offhand, skin_l[i], i)
        update_skin(glove, glove_state[i], i)
        mix = np.clip((i - 155) / 38, 0.0, 1.0)
        mix = mix * mix * (3 - 2 * mix)
        look = unit((1 - mix) * origin_l + mix * (u - 0.21 * axis[i]) - neck)
        forward = unit(look + np.array([0.16, -0.065, 0.12]))
        normal = unit(np.cross(forward, Y))
        locate(head, neck, np.column_stack([forward, np.cross(normal, forward), normal]))

    return (
        update,
        root,
        (
            chest,
            head,
            left_upper,
            left_fore,
            left_hinge,
            upper,
            fore,
            hinge,
        ),
    )


def brush():
    hub = empty("Free body")
    disc([0, 0, 0.026], 0.012, 0.392, seat, hub, Z)
    ball([0, 0, 0.222], [0.012, 0.012, 0.01], seat, hub)
    disc([0, 0, 0.211], 0.0122, 0.006, aqua, hub, Z)
    disc([0, 0, -0.139], 0.0123, 0.016, aqua, hub, Z)
    ball([0, 0, -0.18], 0.017, seat, hub)
    lathe(
        [
            (h, r, r, 0.0)
            for h, r in [
                (-0.018, 0.012),
                (-0.018, 0.089),
                (-0.017, 0.093),
                (-0.014, 0.094),
                (-0.011, 0.092),
                (-0.009, 0.086),
                (-0.006, 0.052),
                (-0.004, 0.023),
                (0.0, 0.019),
                (0.004, 0.016),
                (0.004, 0.012),
            ]
        ],
        seat,
        hub,
        True,
        112,
    )
    disc([0, 0, -0.015], 0.0941, 0.002, steel, hub, Z)
    disc([0, 0, 0.005], 0.015, 0.004, steel, hub, Z)
    n = int(cache["n"]) // 7
    tufts = 9
    phi = np.arange(tufts) * 2.4
    uv = np.column_stack([np.cos(phi), np.sin(phi)]) * np.sqrt(np.arange(tufts)[:, None] / tufts) * 0.0028
    alpha = np.arange(5) * TAU / 5
    rim = 0.00055 * np.column_stack([np.cos(alpha), np.sin(alpha)])

    # Each simulated bundle supplies the complete centreline for nine visual filaments.
    def geometry(i):
        p = pos[i, : 7 * n].reshape(n, 7, 3)
        tangent = np.gradient(p, axis=1)
        tangent /= np.linalg.norm(tangent, axis=2, keepdims=True)
        a = np.cross(tangent, np.where(abs(tangent[:, 0:1, 1:2]) > 0.94, X, Y))
        a /= np.maximum(1e-8, np.linalg.norm(a, axis=2, keepdims=True))
        b = np.cross(tangent, a)
        delta = uv[:, None, None, :] * np.linspace(0.52, 1, 7)[None, :, None, None] + rim[None, None, :, :]
        return (p[:, None, :, None, :] + np.einsum("niab,tika->ntikb", np.stack([a, b], 2), delta)).reshape(-1, 3)

    v = geometry(0)
    k = np.arange(n * tufts)[:, None, None] * 35 + np.arange(6)[None, :, None] * 5 + np.arange(5)
    nxt = k + 1 - (k % 5 == 4) * 5
    f = np.stack([k, nxt, nxt + 5, k + 5], 3).reshape(-1, 4)
    nylon = mesh("Bundles", v, f, bristle, smooth=True)
    nylon.data.materials.append(mat("Flex | lagoon nylon", "0485A6", 0, 0.32))
    nylon.data.polygons.foreach_set("material_index", np.repeat((np.arange(n) % 5 < 2).astype("i"), tufts * 30))
    surf = bpy.data.objects.new("SPH wash", bpy.data.meshes.new("Surface"))
    bpy.context.collection.objects.link(surf)

    def update(i):
        hub.location = body[i, :3]
        hub.rotation_mode = "QUATERNION"
        hub.rotation_quaternion = Quaternion(np.roll(body[i, 3:], 1))
        nylon.data.vertices.foreach_set("co", geometry(i).astype("f").ravel())
        nylon.data.update()
        with np.load(root / "surface" / f"{i:04d}.npz") as data:
            v, f = data["v"], data["f"]
        m = bpy.data.meshes.new("Surface")
        m.vertices.add(len(v))
        m.vertices.foreach_set("co", v.ravel())
        m.loops.add(3 * len(f))
        m.loops.foreach_set("vertex_index", f.ravel())
        m.polygons.add(len(f))
        m.polygons.foreach_set("loop_start", np.arange(len(f), dtype="i") * 3)
        m.polygons.foreach_set("use_smooth", np.full(len(f), True))
        m.materials.append(liquid)
        m.update()
        old = surf.data
        surf.data = m
        bpy.data.meshes.remove(old)

    return update


if not os.getenv("MODEL"):
    interior()
    move_lid = ceramic()
    rack()
move, humanoid, moving = robot()
# Consolidate static meshes in the same rigid frame before rendering.
groups = {}
for ob in list(sc.objects):
    if ob.type == "MESH" and not ob.get("Latex"):
        groups.setdefault(ob.parent, []).append(ob)
bpy.ops.object.select_all(action="DESELECT")
for group in groups.values():
    if len(group) < 2:
        continue
    for ob in group:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = group[0]
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
    bpy.ops.object.select_all(action="DESELECT")
if os.getenv("MODEL"):
    # Save the robot alone with editable transform keys in its original workspace.
    for obj in list(sc.objects):
        if obj.type == "MESH" and obj.parent is None:
            bpy.data.objects.remove(obj, do_unlink=True)
    sc.frame_start = 1
    sc.frame_end = len(pos) - 1
    rig = bpy.data.collections.new("Onyx | Kneeling service humanoid")
    sc.collection.children.link(rig)
    for obj in [humanoid, *humanoid.children_recursive]:
        for old in list(obj.users_collection):
            old.objects.unlink(obj)
        rig.objects.link(obj)
    previous = {}
    for i in range(sc.frame_end):
        move(i)
        for obj in moving:
            if i and previous[obj].dot(obj.rotation_quaternion) < 0:
                obj.rotation_quaternion.negate()
            previous[obj] = obj.rotation_quaternion.copy()
            obj.keyframe_insert(data_path="location", frame=i + 1)
            obj.keyframe_insert(data_path="rotation_quaternion", frame=i + 1)
    sc.frame_set(1)
    sc.camera = camera("Onyx", [-0.54, 0, 0.61], [0.59, -2.16, 1.39], 36)
    sc.render.film_transparent = True
    sc.render.filepath = "//renders/onyx-"
    sc.render.image_settings.color_mode = "RGBA"
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.region_3d.view_perspective = "CAMERA"
                view.region_3d.view_camera_zoom = 5
                view.overlay.show_overlays = False
                view.shading.color_type = "MATERIAL"
                view.shading.show_cavity = True
    sc["Motion"] = (
        "Object keyframes, frames 1-960 at 60 fps. The left hand lifts the hinged seat before returning above the knee."
    )
    sc["Use"] = "Append the Onyx collection for the humanoid alone. The arm and head follow a precomputed tool path."
    bpy.ops.wm.save_as_mainfile(filepath=os.environ["MODEL"], compress=True)
    sys.exit(0)
sweep = brush()
wide = camera("Washroom", [-0.23, -0.037, 0.57], [0.53, -2.18, 1.55], 34)
detail = camera("Contact", [0.028, 0.036, 0.36], [0.14, -0.393, 1.056], 62)
section = camera("Inner wall", [0.014, 0.045, 0.367], [0.135, -0.356, 0.824], 52)
grasp = camera("Grip", [-0.164, -0.045, 0.645], [0.29, -0.754, 0.825], 51)
if os.getenv("PORTRAIT"):
    sc.render.resolution_y = sc.render.resolution_x * 5 // 4
    wide = detail = camera("Portrait", [-0.342, 0, 0.634], [0.50, -2.36, 1.52], 45)
side = camera("Side elevation", [-0.28, 0, 0.545], [0.40, -2.48, 1.405], 34)
# Cut on the first visible motion of the seat. Both views use the same clock.
lift_cut = int(np.flatnonzero(lid_angle > np.radians(0.5))[0])
opening = camera("Lift", [-0.147, 0.192, 0.542], [-0.195, 0.628, 1.099], 18)
pickup = camera("Dock", [-0.148, -0.312, 0.554], [0.128, -1.402, 0.897], 30)
closing = camera("Glove closing", [-0.114, -0.316, 0.553], [0.352, -0.721, 0.792], 57)
closing.data.dof.use_dof = True
closing.data.dof.aperture_fstop = 6.3
closing.data.dof.focus_distance = np.linalg.norm(np.array(closing.location) - [-0.061, -0.338, 0.558])
proof = os.getenv("PROOF")
ids = list(map(int, proof.split(","))) if proof else list(range(len(pos) - 1))
folder = root / ("portraits" if os.getenv("PORTRAIT") else "proof" if proof else "frames")
folder.mkdir(exist_ok=True)
for i in ids[int(os.getenv("WORKER", "0")) :: int(os.getenv("WORKERS", "1"))]:
    file = folder / f"{i:04d}.png"
    if file.exists() and not proof:
        continue
    move(i)
    move_lid(i)
    sweep(i)
    j = i - scrub_at
    sc.camera = (
        wide
        if os.getenv("PORTRAIT")
        else side
        if i < lift_cut
        else opening
        if i < 180
        else closing
        if 226 <= i < 377
        else pickup
        if i < 446
        else wide
        if j < 76 or j >= 365
        else grasp
        if 151 <= j < 274
        else section
        if 274 <= j < 365
        else detail
    )
    sc.render.filepath = str(file)
    bpy.ops.render.render(write_still=True)
