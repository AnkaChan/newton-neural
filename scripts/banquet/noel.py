"""Light and render the recorded G1 banquet in Blender Cycles."""

import math
import os
from math import cos, pi, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

root = Path("data/banquet/noel").resolve()
take = os.getenv("TAKE", "pull")
out = root / os.getenv("JOB", "proof")
out.mkdir(parents=True, exist_ok=True)
data = dict(np.load(root / take / "poses.npz"))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.name = "Winter supper"
sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
use_optix = os.getenv("DEVICE", "OPTIX") == "OPTIX" and any(
    d.type == "OPTIX" for d in prefs.get_devices_for_type("OPTIX")
)
if use_optix:
    prefs.compute_device_type = "OPTIX"
    for gpu in prefs.devices:
        gpu.use = gpu.type == "OPTIX"
sc.cycles.device = "GPU" if use_optix else "CPU"
sc.cycles.samples = int(os.getenv("SPP", "16"))
sc.cycles.max_bounces = 14
sc.cycles.diffuse_bounces = 2
sc.cycles.glossy_bounces = 4
sc.cycles.transmission_bounces = 13
sc.cycles.transparent_max_bounces = 12
sc.cycles.caustics_reflective = False
sc.cycles.caustics_refractive = False
sc.cycles.sample_clamp_indirect = 4
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPTIX" if use_optix else "OPENIMAGEDENOISE"
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = 0.03
sc.render.use_persistent_data = True
sc.render.resolution_x = int(os.getenv("WIDTH", "960"))
sc.render.resolution_y = sc.render.resolution_x * 9 // 16
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.compression = 15
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = -0.56
sc.world = bpy.data.worlds.new("Winter sky")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.57, 0.72, 0.95, 1)
sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.16
sc.render.fps = 24
rng = np.random.default_rng(128)
mats = {}


def collection(name):
    group = bpy.data.collections.new(name)
    sc.collection.children.link(group)
    view = bpy.context.view_layer
    view.active_layer_collection = view.layer_collection.children[group.name]


def node(m, key):
    return m.node_tree.nodes.new("ShaderNode" + key)


def link(m, a, b):
    m.node_tree.links.new(a, b)


def mat(name, color, rough=0.4, metal=0.0, coat=0.0, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    mats[name] = m
    m.diffuse_color = (*color, 1)
    b = m.node_tree.nodes["Principled BSDF"]
    for field, value in [
        ("Base Color", (*color, 1)),
        ("Roughness", rough),
        ("Metallic", metal),
        ("Coat Weight", coat),
        ("Coat Roughness", 0.27),
        ("Specular IOR Level", 0.34),
    ]:
        b.inputs[field].default_value = value
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
        m.cycles.emission_sampling = "NONE"
    return m, b


def noise(m, coord, scale, detail=3.0):
    tex = node(m, "TexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = detail
    link(m, coord, tex.inputs["Vector"])
    return tex.outputs["Fac"]


def bump(m, b, texture, strength, distance):
    n = node(m, "Bump")
    n.inputs["Strength"].default_value = strength
    n.inputs["Distance"].default_value = distance
    link(m, texture, n.inputs["Height"])
    link(m, n.outputs[0], b.inputs["Normal"])


def wood(name, dark, light):
    m, b = mat(name, light, 0.4, 0, 0.14)
    v = node(m, "VectorMath")
    v.operation = "MULTIPLY"
    v.inputs[1].default_value = (2.8, 65.0, 52.0)
    link(m, node(m, "TexCoord").outputs["Object"], v.inputs[0])
    f = noise(m, v.outputs[0], 2.7, 5.0)
    ramp = node(m, "ValToRGB")
    for e, p, c in zip(ramp.color_ramp.elements, [0.24, 0.76], [dark, light], strict=True):
        e.position = p
        e.color = (*c, 1)
    link(m, f, ramp.inputs[0])
    link(m, ramp.outputs[0], b.inputs["Base Color"])
    bump(m, b, f, 0.21, 0.00045)


def dielectric(name, color, ior, rough, amount, clear):
    m, b = mat(name, color, rough)
    b.inputs["IOR"].default_value = ior
    b.inputs["Transmission Weight"].default_value = amount
    path = node(m, "LightPath")
    mix = node(m, "MixShader")
    transparent = node(m, "BsdfTransparent")
    transparent.inputs[0].default_value = (*clear, 1)
    link(m, path.outputs["Is Shadow Ray"], mix.inputs[0])
    link(m, b.outputs[0], mix.inputs[1])
    link(m, transparent.outputs[0], mix.inputs[2])
    link(m, mix.outputs[0], m.node_tree.nodes["Material Output"].inputs[0])
    return m, b


def linen():
    m, b = mat("Linen", (0.86, 0.78, 0.62), 0.81)
    b.inputs["Sheen Weight"].default_value = 0.20
    # A repeating woven stripe in material coordinates, fixed to the simulated triangles.
    uv = node(m, "TexCoord").outputs["UV"]

    def op(key, a, b):
        n = node(m, "Math")
        n.operation = key
        for i, x in enumerate((a, b)):
            if isinstance(x, float):
                n.inputs[i].default_value = x
            else:
                link(m, x, n.inputs[i])
        return n.outputs[0]

    split = node(m, "SeparateXYZ")
    link(m, uv, split.inputs[0])
    ds = [
        op("MULTIPLY", op("MINIMUM", v, op("SUBTRACT", 1.0, v)), length)
        for v, length in zip(split.outputs[:2], [0.465, 0.72], strict=True)
    ]
    edge = op("MINIMUM", *ds)
    ramp = node(m, "ValToRGB")
    r = ramp.color_ramp
    r.interpolation = "LINEAR"
    cream = (0.81, 0.727, 0.615, 1)
    red = (0.425, 0.026, 0.016, 1)
    for e in r.elements:
        e.color = cream
    for a, h in [(0.009, 0.0011), (0.020, 0.004), (0.033, 0.0015)]:
        for x, c in [(a - h - 0.00032, cream), (a - h, red), (a + h, red), (a + h + 0.00032, cream)]:
            r.elements.new(x * 22).color = c
    link(m, op("MULTIPLY", edge, 22.0), ramp.inputs[0])
    link(m, ramp.outputs[0], b.inputs["Base Color"])
    bump(m, b, noise(m, uv, 655.0, 2.0), 0.25, 0.00028)


def materials():
    mat("Pearl", (0.58, 0.615, 0.626), 0.39, 0.18, 0.09)
    mat("Graphite", (0.019, 0.024, 0.031), 0.395, 0.25)
    mat("Visor", (0.006, 0.015, 0.022), 0.18, 0.4, 0.32)
    mat("Ink", (0.014, 0.079, 0.087), 0.3)
    mat("Porcelain", (0.91, 0.855, 0.74), 0.23, 0, 0.3)
    mat("Gold", (0.81, 0.445, 0.13), 0.245, 0.87)
    mat("Brass", (0.48, 0.235, 0.061), 0.36, 0.74)
    mat("Pewter", (0.56, 0.59, 0.63), 0.29, 0.87)
    mat("Ebony", (0.055, 0.016, 0.009), 0.33, 0, 0.1)
    mat("Bottle", (0.009, 0.049, 0.021), 0.2, 0.16, 0.34)
    mat("Merlot", (0.34, 0.012, 0.014), 0.29, 0.35, 0.15)
    mat("Vellum", (0.78, 0.667, 0.43), 0.63)
    mat("Leaf", (0.035, 0.145, 0.024), 0.44)
    mat("Moss", (0.156, 0.26, 0.237), 0.77)
    mat("Moulding", (0.124, 0.218, 0.193), 0.50)
    mat("Ivory", (0.77, 0.69, 0.52), 0.68)
    mat("Bough", (0.012, 0.065, 0.037), 0.67)
    mat("Fir", (0.034, 0.12, 0.064), 0.63)
    mat("Bauble", (0.32, 0.008, 0.01), 0.31, 0.45, 0.17)
    mat("Fairy light", (1.0, 0.51, 0.145), 0.31, emit=7.0)
    mat("Honey light", (1.0, 0.31, 0.062), 0.25, emit=4.0)
    mat("Snow light", (1.0, 0.79, 0.47), 0.3, emit=5.0)
    dielectric("Crystal", (0.985, 0.998, 1.0), 1.45, 0.068, 1.0, (0.94, 0.965, 0.973))
    dielectric("Champagne", (1.0, 0.398, 0.036), 1.335, 0.085, 0.74, (0.98, 0.65, 0.22))
    for i, c in enumerate([(0.94, 0.181, 0.009), (0.98, 0.45, 0.013), (0.45, 0.018, 0.006)]):
        m, b = mat("Citrus" + str(i), c, 0.44, 0, 0.095)
        bump(m, b, noise(m, node(m, "TexCoord").outputs["Generated"], 65.0), 0.31, 0.0019)
    linen()
    wood("Walnut", (0.082, 0.025, 0.009), (0.333, 0.125, 0.043))
    wood("Oak", (0.098, 0.063, 0.039), (0.269, 0.181, 0.113))


def obj(name, block, location=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, block)
    bpy.context.collection.objects.link(o)
    o.parent = parent
    o.location = location
    return o


def geometry(name, v, f, smooth=True):
    mesh = bpy.data.meshes.new(name)
    v = np.asarray(v, dtype="f")
    f = np.asarray(f, dtype="i")
    mesh.vertices.add(len(v))
    mesh.vertices.foreach_set("co", v.ravel())
    mesh.loops.add(f.size)
    mesh.loops.foreach_set("vertex_index", f.ravel())
    mesh.polygons.add(len(f))
    mesh.polygons.foreach_set("loop_start", np.arange(len(f), dtype="i") * f.shape[1])
    if smooth:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(f), dtype=bool))
    mesh.update()
    return mesh


def shape(name, v, f, material, p=(0, 0, 0), parent=None, smooth=True, bevel=0):
    mesh = geometry(name, v, f, smooth)
    if name.endswith("_link") or name == "pelvis":
        mesh.set_sharp_from_angle(angle=math.radians(42))
    mesh.materials.append(mats[material])
    o = obj(name, mesh, p, parent)
    if bevel:
        mod = o.modifiers.new("Edge radius", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        mod.harden_normals = True
    return o


def box(name, p, size, material, bevel=0, parent=None):
    v = np.array([(i, j, k) for k in (-1, 1) for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]) * np.array(size) / 2
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return shape(name, v, f, material, p, parent, False, bevel)


def lathe(name, profile, material, parent=None, p=(0, 0, 0), n=96):
    t = np.arange(n) * 2 * pi / n
    v = np.vstack([np.column_stack([np.cos(t) * r, np.sin(t) * r, np.full(n, z)]) for r, z in profile])
    a = np.arange(len(v) - n)
    b = a // n * n + (a + 1) % n
    return shape(name, v, np.column_stack([a, b, b + n, a + n]), material, p, parent)


def ring(name, r, z, wire, material, parent=None):
    return lathe(name, [(r + wire * cos(t), z + wire * sin(t)) for t in np.linspace(0, 2 * pi, 11)], material, parent)


spheres = {}


def ball(name, p, r, material, parent=None, n=18):
    key = (n, material)
    if key in spheres:
        o = obj(name, spheres[key], p, parent)
    else:
        o = lathe(name, [(cos(a), sin(a)) for a in np.linspace(-pi / 2, pi / 2, n // 2 + 1)], material, parent, p, n)
        spheres[key] = o.data
    o.scale = (r, r, r) if np.isscalar(r) else r
    return o


def light(name, location, target, color, power, w, h):
    block = bpy.data.lights.new(name, "AREA")
    block.energy = power
    block.shape = "RECTANGLE"
    block.size = w
    block.size_y = h
    block.color = color
    o = obj(name, block, location)
    o.rotation_euler = (Vector(target) - o.location).to_track_quat("-Z", "Y").to_euler()


def room():
    collection("Dining room")
    box("Walnut table", (1.13, 0, -0.035), (0.92, 0.96, 0.07), "Walnut", 0.006)
    box("Inlay", (1.13, 0, -0.072), (0.907, 0.948, 0.006), "Brass", 0.002)
    box("Apron", (1.13, 0, -0.112), (0.84, 0.88, 0.082), "Walnut", 0.004)
    for x in [0.77, 1.49]:
        for y in [-0.387, 0.387]:
            box("Leg", (x, y, -0.46), (0.062, 0.062, 0.76), "Walnut", 0.003)
    box("Parquet", (0, 0, -0.87), (15, 15, 0.06), "Oak")
    box("Sage wall", (0, 1.85, 1), (14, 0.12, 6), "Moss")
    box("West wall", (-2.10, 0, 1), (0.1, 10, 6), "Moss")
    for x in np.arange(-2, 3, 0.60):
        for z, h in [(-0.497, 0.50), (0.46, 1.21)]:
            for side in (-1, 1):
                box("Panel", (x + side * 0.263, 1.783, z), (0.017, 0.018, h + 0.016), "Moulding", 0.004)
                box("Panel", (x, 1.783, z + side * h / 2), (0.526, 0.018, 0.017), "Moulding", 0.004)
    for z in (-0.805, -0.191, 1.1):
        box("Trim", (0, 1.765, z), (9, 0.052, 0.044), "Moulding", 0.006)
        box("Beading", (0, 1.738, z + 0.013), (9, 0.008, 0.004), "Brass", 0.001)
    light("Winter window", (-0.90, -1.18, 1.45), (0.64, 0, 0), (1, 0.93, 0.84), 145, 1.44, 1.68)
    light("Sky fill", (2.35, -1.01, 1.38), (0.65, 0, 0), (0.78, 0.89, 1.0), 47, 1.65, 1.45)
    light("Champagne rim", (0.12, 0.99, 1.48), (0.82, 0, 0.1), (1.0, 0.805, 0.616), 66, 1.08, 0.72)
    light("Strip", (1.98, 0.32, 0.78), (0.88, -0.08, 0.15), (1.0, 0.95, 0.85), 16, 0.22, 1.32)
    light("Left bounce", (-1.28, 0.6, 0.81), (0.1, 0, 0.04), (0.78, 0.88, 1.0), 36, 0.85, 1.2)


def christmas():
    collection("Christmas fir")
    # Dense tapered needles grow from drooping tiers of branchlets.
    cx, cy = 1.048, 1.21
    lathe("Tree trunk", [(0.052, -0.84), (0.017, 0.81)], "Ebony", p=(cx, cy, 0))
    sticks = []
    for tier in range(22):
        u = tier / 22
        for branch in range(13):
            phi = 2 * pi * (branch / 13 + tier * 0.073) + rng.uniform(-0.13, 0.13)
            axis = np.array([cos(phi), sin(phi), 0])
            perp = np.array([-sin(phi), cos(phi), 0])
            radius = (0.48 * (1 - u) ** 0.75 + 0.016) * rng.uniform(0.84, 1.09)
            origin = np.array([cx, cy, -0.45 + 1.36 * u + rng.uniform(-0.038, 0.038)])
            for j in range(14):
                r = 0.11 + 0.06 * j
                side = 1 - 2 * (j % 2)
                start = origin + radius * (axis * r - [0.0, 0.0, 0.26 * r**0.6])
                end = start + (0.04 + 0.19 * radius) * (
                    0.65 * axis + side * perp * rng.uniform(0.36, 1.0) + [0, 0, rng.uniform(-0.5, 0.57)]
                )
                sticks.append((start, end))
    pairs = np.array(sticks)
    a, b = pairs[:, 0], pairs[:, 1]
    stems = b - a
    for i, leaf in enumerate(["Bough", "Fir"]):
        count = 48 if not i else 24
        l = len(sticks) * count
        base = np.repeat(a, count, axis=0) + rng.random((l, 1)) * np.repeat(stems, count, axis=0)
        tip = base + rng.normal(0, 0.012, (l, 3)) + np.repeat(stems, count, axis=0) * 0.20
        cross = rng.normal(0, 0.0021, (l, 3))
        v = np.stack([base - cross, base + cross, tip], axis=1).reshape(-1, 3)
        shape("Needles", v, np.arange(len(v)).reshape(-1, 3), leaf, smooth=False)
    for i in range(8):
        for k in range(32):
            u = (i + k / 32) / 8
            theta = 2 * pi * k / 32 + 0.28 * i
            r = (0.485 * (1 - u) ** 0.75 + 0.05) * rng.uniform(0.97, 1.05)
            x = cx + cos(theta) * r
            y = cy + sin(theta) * r
            z = -0.54 + u * 1.41 + rng.uniform(-0.036, 0.036)
            ball(
                "Star light",
                (x, y, z),
                rng.uniform(0.0045, 0.0085),
                rng.choice(["Fairy light", "Honey light", "Snow light"]),
                n=10,
            )
            if k % 4 == 0:
                ball(
                    "Ornament",
                    (x, y, z - 0.05),
                    rng.uniform(0.022, 0.038),
                    rng.choice(["Gold", "Bauble", "Bauble"]),
                    n=24,
                )
    for p, r in [((1.06, 1.05, -0.21), 0.155), ((1.01, 1.28, 0.28), 0.125)]:
        bulb = bpy.data.lights.new("Tree light", "POINT")
        bulb.color = (1, 0.41, 0.13)
        bulb.energy = 6
        bulb.shadow_soft_size = r
        obj("Tree light", bulb, p)


def props():
    collection("Table setting")
    groups = [obj(f"Body {i:02}", None) for i in range(22)]
    for i, par in enumerate(groups[:14]):
        if i:
            for src in list(groups[0].children):
                obj(src.name, src.data, parent=par)
            continue
        lathe(
            "Crystal coupe",
            [
                (0, 0.0001),
                (0.033, 0.0001),
                (0.036, 0.0004),
                (0.0368, 0.0015),
                (0.0365, 0.0029),
                (0.034, 0.0037),
                (0.019, 0.0047),
                (0.011, 0.0059),
                (0.006, 0.008),
                (0.004, 0.012),
                (0.003, 0.019),
                (0.0028, 0.048),
                (0.003, 0.061),
                (0.004, 0.069),
                (0.008, 0.073),
                (0.017, 0.076),
                (0.023, 0.08),
                (0.028, 0.085),
                (0.034, 0.093),
                (0.04, 0.102),
                (0.045, 0.111),
                (0.0499, 0.1247),
                (0.0492, 0.125),
                (0.0485, 0.1247),
                (0.0438, 0.111),
                (0.0385, 0.102),
                (0.0326, 0.093),
                (0.026, 0.085),
                (0.021, 0.081),
                (0.015, 0.079),
                (0, 0.079),
            ],
            "Crystal",
            par,
        )
        ring("Gold lip", 0.0494, 0.1248, 0.00065, "Gold", par)
        ring("Foot rim", 0.0362, 0.0023, 0.00038, "Gold", par)
    par = groups[14]
    lathe(
        "Porcelain",
        [
            (0, -0.008),
            (0.048, -0.008),
            (0.049, -0.009),
            (0.054, -0.009),
            (0.055, -0.008),
            (0.067, -0.005),
            (0.077, 0.0003),
            (0.091, 0.009),
            (0.093, 0.011),
            (0.0925, 0.012),
            (0.089, 0.012),
            (0.08, 0.009),
            (0.068, 0.002),
            (0.059, -0.001),
            (0.053, -0.002),
            (0, -0.002),
        ],
        "Porcelain",
        par,
    )
    ring("Celadon", 0.0901, 0.0117, 0.00098, "Ink", par)
    ring("Porcelain gilt", 0.0922, 0.012, 0.00038, "Gold", par)
    ring("Fine line", 0.087, 0.0116, 0.00029, "Gold", par)
    par = groups[15]
    box("Handle", (0, -0.033, 0), (0.013, 0.109, 0.006), "Pewter", 0.0026, par)
    box("Shoulder", (0, 0.032, 0.001), (0.026, 0.025, 0.004), "Pewter", 0.0018, par)
    for x in (-0.011, -0.0037, 0.0037, 0.011):
        box("Tine", (x, 0.061, 0.002), (0.0034, 0.041, 0.0027), "Pewter", 0.0013, par)
    par = groups[16]
    box("Rosewood", (0, -0.039, 0), (0.015, 0.091, 0.009), "Ebony", 0.0037, par)
    box("Blade", (-0.002, 0.043, 0), (0.019, 0.081, 0.003), "Pewter", 0.0014, par)
    for y in (-0.066, -0.017):
        ball("Rivet", (0, y, 0.0044), (0.0016, 0.0016, 0.0004), "Gold", par)
    for i, r in enumerate([0.036, 0.034, 0.033]):
        par = groups[17 + i]
        ball("Clementine", (0, 0, 0), (r, r, r * 0.984), "Citrus" + str(i), par, n=44)
        ball("Leaf", (0.013, 0, r), (0.019, 0.006, 0.002), "Leaf", par).rotation_euler.y = -0.18
    par = groups[20]
    lathe(
        "Claret",
        [
            (0, 0.0001),
            (0.033, 0.0001),
            (0.037, 0.001),
            (0.039, 0.004),
            (0.039, 0.18),
            (0.038, 0.19),
            (0.035, 0.202),
            (0.024, 0.218),
            (0.017, 0.226),
            (0.014, 0.232),
            (0.014, 0.299),
            (0, 0.299),
        ],
        "Bottle",
        par,
    )
    lathe(
        "Foil",
        [(0.0143, 0.237), (0.0144, 0.281), (0.016, 0.285), (0.016, 0.294), (0.0144, 0.30), (0, 0.301)],
        "Merlot",
        par,
    )
    for z in [0.242, 0.286, 0.292]:
        ring("Foil line", 0.0145 if z < 0.26 else 0.016, z, 0.0006, "Gold", par)
    lathe("Label", [(0.0392, 0.044), (0.0392, 0.143)], "Vellum", par)
    for z in [0.048, 0.052, 0.134, 0.138]:
        ring("Gold line", 0.0392, z, 0.0007, "Gold", par)
    for y, r, m in [(-0.039, 0.014, "Gold"), (-0.0398, 0.012, "Merlot")]:
        ball("Seal", (0, y, 0.105), (r, 0.0015, r), m, par, n=30)
    for z, w in [(0.082, 0.024), (0.078, 0.034), (0.070, 0.016)]:
        box("Press", (0, -0.0394, z), (w, 0.0005, 0.0014), "Ink", 0.00015, par)
    par = groups[21]
    lathe(
        "Wine glass",
        [
            (0, 0),
            (0.037, 0),
            (0.038, 0.002),
            (0.036, 0.004),
            (0.01, 0.006),
            (0.004, 0.011),
            (0.003, 0.02),
            (0.003, 0.082),
            (0.006, 0.091),
            (0.025, 0.101),
            (0.039, 0.116),
            (0.045, 0.14),
            (0.043, 0.16),
            (0.035, 0.192),
            (0.0337, 0.192),
            (0.0417, 0.16),
            (0.0436, 0.14),
            (0.0376, 0.116),
            (0.023, 0.102),
            (0, 0.097),
        ],
        "Crystal",
        par,
    )
    ring("Wine lip", 0.0344, 0.192, 0.00065, "Gold", par)
    return groups


def setup():
    materials()
    room()
    christmas()
    props_list = props()
    collection("G1")
    robot = []
    with np.load(root / "g1.npz") as g:
        for i, label in enumerate(g["labels"]):
            material = "Graphite" if g["material"][i] == 0 else "Pearl"
            robot.append(shape(str(label), g[f"v{i}"], g[f"f{i}"], material))
    anchor = obj("Head reference", None)
    robot.append(anchor)
    ball("Visor", (0.021, 0, 0.389), (0.056, 0.064, 0.076), "Visor", anchor, n=68)
    for sign in (-1, 1):
        ball("Optical sensor", (0.072, sign * 0.024, 0.395), (0.005, 0.007, 0.007), "Graphite", anchor, n=24)
    collection("NeDO and SPH")
    points = data["cloth"][0]
    tri = data["triangles"]
    fabric = shape("Linen", points.reshape(-1, 3), tri, "Linen")
    uv = fabric.data.uv_layers.new(name="Linen weave")
    h, w = points.shape[:2]
    coords = np.indices((h, w))[::-1].reshape(2, -1).T / [w - 1, h - 1]
    uv.data.foreach_set("uv", coords[tri.ravel()].astype("f").ravel())
    fluid = obj("Champagne", bpy.data.meshes.new("SPH"))
    cam = bpy.data.cameras.new("Portrait lens")
    sc.camera = obj("Camera", cam)
    cam.clip_start = 0.008
    cam.dof.use_dof = True
    cam.dof.aperture_blades = 8
    return robot, props_list, fabric, fluid


def compose(shot, i):
    if shot == "hand":
        hands = data["hands"][i]
        aim = (hands[9, :3] + hands[10, :3]) * 0.5 + np.array([0.005, 0.0, 0.022])
        eye = aim + np.array([0.205, -0.70, 0.112])
        scale = 0.30
        stop = 6.3
    elif shot == "detail":
        eye = [1.65, -0.75, 1.42]
        aim = [0.89, -0.043, 0.091]
        scale = 0.39
        stop = 4.5
    else:
        eye = [1.86, -2.32, 1.03]
        aim = [0.625, 0, 0.049]
        scale = 0.323
        stop = 3.1
    o = sc.camera
    o.location = eye
    vec = Vector(aim) - o.location
    o.rotation_euler = vec.to_track_quat("-Z", "Y").to_euler()
    o.data.lens = 18 / scale
    o.data.dof.focus_distance = vec.length
    o.data.dof.aperture_fstop = stop


def update(i):
    for o, r in zip(robot, data["robot"][i], strict=True):
        o.matrix_world = Matrix([*r.tolist(), [0, 0, 0, 1]])
    for o, r in zip(bodies, data["cups"][i], strict=True):
        o.location = r[:3]
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = Quaternion(r[[6, 3, 4, 5]].tolist())
    cloth.data.vertices.foreach_set("co", data["cloth"][i].ravel())
    cloth.data.update()
    with np.load(root / take / f"liquid-{i:03}.npz") as soup:
        old = liquid.data
        liquid.data = geometry("Wine", soup["v"], soup["f"])
        liquid.data.materials.append(mats["Champagne"])
        bpy.data.meshes.remove(old)


robot, bodies, cloth, liquid = setup()
jobs = []
for part in os.getenv("SHOTS", "wide,29;hand,30;detail,20").split(";"):
    view, start, *stop = part.split(",")
    jobs.extend((view, i) for i in range(int(start), int(stop[0]) + 1 if stop else int(start) + 1))
for shot, i in jobs[int(os.getenv("WORKER", "0")) :: int(os.getenv("WORKERS", "1"))]:
    path = out / f"{shot}-{i:03}.png"
    if path.exists() and os.getenv("RESUME"):
        continue
    update(i)
    compose(shot, i)
    sc.render.filepath = str(path)
    if os.getenv("SAVE"):
        # Save a portable, self-contained still, even on systems without OptiX.
        sc.cycles.device = "CPU"
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
        sc.render.filepath = "//" + path.name
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.spaces.active.overlay.show_overlays = False
                area.spaces.active.shading.color_type = "MATERIAL"
        bpy.ops.wm.save_as_mainfile(filepath=str(path.with_suffix(".blend")), compress=True, relative_remap=False)
        if use_optix:
            sc.cycles.device = "GPU"
            sc.cycles.denoiser = "OPTIX"
        sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
