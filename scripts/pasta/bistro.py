"""Render the recorded NeDO ragù in a Blender Cycles tabletop set."""

import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
from geometry import ROOT, capture, cutlery, geo, pose, tubes
from setdress import decorate

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
out = ROOT / "daylight"
out.mkdir(exist_ok=True)
sc.name = "Daylight | Spaghetti al ragù"
sc.render.engine = "CYCLES"
sc.cycles.device = "GPU"
sc.cycles.max_bounces = 5
sc.cycles.diffuse_bounces = 3
sc.cycles.glossy_bounces = 3
sc.cycles.sample_clamp_indirect = 4
sc.cycles.use_denoising = True
sc.render.resolution_x = 3840
sc.render.resolution_y = 2160
sc.render.resolution_percentage = int(os.getenv("PCT", "25"))
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.cycles.samples = int(os.getenv("SPP", "10"))
sc.cycles.adaptive_threshold = 0.016
sc.cycles.denoiser = "OPTIX"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.world = bpy.data.worlds.new("Fill")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.68, 0.76, 0.85, 1)
sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.31
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
devices = [d for d in prefs.devices if d.type == "OPTIX"]
skip_devices = int(os.getenv("SKIP_GPU", "0"))
devices = devices[skip_devices:]
worker = int(os.getenv("WORKER", "0"))
workers = int(os.getenv("WORKERS", "1"))
for d in prefs.devices:
    d.use = d.type == "OPTIX" and (worker == -1 or d.id == devices[worker].id)


def collection(name):
    c = bpy.data.collections.new(name)
    sc.collection.children.link(c)
    return c


stage = collection("Trattoria • set")
meal = collection("NeDO • simulation")
mats = {}


def mat(name, color, rough=0.35, metal=0.0, coat=0.0, sss=0.0):
    m = bpy.data.materials.new(name)
    mats[name] = m
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.31
    b.inputs["Specular IOR Level"].default_value = 0.275
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Scale"].default_value = 0.0035
    return m, b


def node(m, kind, x, y):
    n = m.node_tree.nodes.new("ShaderNode" + kind)
    n.location = (x, y)
    return n


def link(m, a, x, b, y):
    m.node_tree.links.new(a.outputs[x], b.inputs[y])


def noise(m, scale, loc=-100, ratio=None):
    n = node(m, "TexNoise", -890, loc)
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = 4
    n.inputs["Roughness"].default_value = 0.61
    co = node(m, "TexCoord", -1390, loc)
    if ratio:
        v = node(m, "VectorMath", -1130, loc)
        v.operation = "MULTIPLY"
        v.inputs[1].default_value = ratio
        link(m, co, "Object", v, 0)
        link(m, v, 0, n, 0)
    else:
        link(m, co, "Object", n, 0)
    return n


def palette(m, n, stops, x=-530, y=220):
    col = node(m, "ValToRGB", x, y)
    for k, (v, rgb) in enumerate(stops):
        f = col.color_ramp.elements[k] if k < 2 else col.color_ramp.elements.new(v)
        f.position = v
        f.color = (*rgb, 1)
    link(m, n, 0, col, 0)
    return col


def grain(m, b, n, dist, strength):
    u = node(m, "Bump", -300, -310)
    u.inputs["Distance"].default_value = dist
    u.inputs["Strength"].default_value = strength
    link(m, n, 0, u, "Height")
    link(m, u, 0, b, "Normal")


m, b = mat("Pasta", (0.94, 0.56, 0.14), 0.51, coat=0.012, sss=0.27)
a = node(m, "Attribute", -1110, 440)
a.attribute_name = "coating"
r = node(m, "Math", -870, 480)
r.operation = "MULTIPLY"
r.inputs[1].default_value = 2.3
link(m, a, "Fac", r, 0)
stain = palette(
    m,
    r,
    [
        (0, (0.785, 0.506, 0.162)),
        (0.1, (0.754, 0.36, 0.099)),
        (0.4, (0.532, 0.11, 0.022)),
        (0.92, (0.305, 0.038, 0.009)),
    ],
)


# Use undeformed strand coordinates so the fine texture moves with each strand.
def starch(scale, y):
    p = node(m, "Attribute", -1680, y)
    p.attribute_name = "rest"
    n = node(m, "TexNoise", -1390, y)
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = 4.0
    link(m, p, "Vector", n, "Vector")
    return n


def multiply(m, base, tex, x, y, fac=1.0):
    mix = node(m, "MixRGB", x, y)
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = fac
    link(m, base, 0, mix, 1)
    link(m, tex, 0, mix, 2)
    return mix


def roughness(m, b, n, lo, hi, x=-620, y=-610):
    v = node(m, "MapRange", x, y)
    v.inputs["From Min"].default_value = 0.28
    v.inputs["From Max"].default_value = 0.72
    v.inputs["To Min"].default_value = lo
    v.inputs["To Max"].default_value = hi
    link(m, n, 0, v, 0)
    link(m, v, 0, b, "Roughness")


dry = starch(58, 74)
pore = starch(335, -384)
pepper = palette(
    m,
    dry,
    [(0.21, (0.05, 0.021, 0.005)), (0.29, (0.63, 0.32, 0.11)), (0.42, (0.96, 0.79, 0.64)), (0.63, (1.05, 1.04, 1.03))],
    -853,
    65,
)
tone = multiply(m, stain, pepper, -255, 246, 0.83)
# Break up the tomato colour over coated strands while keeping bare starch pale.
wet = palette(
    m,
    dry,
    [(0.24, (0.46, 0.24, 0.14)), (0.435, (0.81, 0.61, 0.53)), (0.64, (1.31, 1.38, 1.1)), (0.76, (1.34, 2.4, 1.42))],
    -544,
    610,
)
sauce = multiply(m, tone, wet, -31, 632)
link(m, r, 0, sauce, 0)
link(m, sauce, 0, b, "Base Color")
roughness(m, b, dry, 0.345, 0.558)
relief = node(m, "MixRGB", -957, -286)
link(m, r, 0, relief, 0)
link(m, pore, 0, relief, 1)
link(m, dry, 0, relief, 2)
grain(m, b, relief, 0.0026, 0.52)
b.inputs["Subsurface Scale"].default_value = 0.0075
b.inputs["Specular IOR Level"].default_value = 0.245
for name, base, light, scale, strength in [
    ("Sugo", (0.097, 0.014, 0.003), (0.477, 0.064, 0.011), 42, 0.84),
    ("Beef", (0.055, 0.007, 0.002), (0.38, 0.083, 0.018), 108, 0.62),
]:
    m, b = mat(name, base, 0.51 if name == "Sugo" else 0.625, coat=0.018, sss=0.11)
    ramp = palette(
        m,
        noise(m, scale, 180),
        [(0.31, base), (0.46, (0.241, 0.032, 0.008)), (0.63, light), (0.74, (0.51, 0.115, 0.031))],
    )
    link(m, ramp, 0, b, "Base Color")
    n = noise(m, 84, -260)
    grain(m, b, n, 0.0045, strength)
    if name == "Sugo":
        flakes = palette(
            m,
            n,
            [
                (0.24, (0.028, 0.002, 0.001)),
                (0.36, (0.22, 0.024, 0.002)),
                (0.44, (0.76, 0.49, 0.28)),
                (0.62, (1, 0.96, 0.78)),
                (0.69, (1, 0.53, 0.18)),
                (0.75, (0.22, 0.093, 0.027)),
            ],
            -595,
            -110,
        )
        mix = node(m, "MixRGB", -186, 209)
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 0.68
        link(m, ramp, 0, mix, 1)
        link(m, flakes, 0, mix, 2)
        link(m, mix, 0, b, "Base Color")
    roughness(m, b, n, 0.55, 0.305)
    b.inputs["Specular IOR Level"].default_value = 0.325
m, b = mat("Flesh", (0.25, 0.041, 0.013), 0.447, sss=0.075)
ramp = palette(
    m,
    noise(m, 53, 270),
    [
        (0.265, (0.051, 0.004, 0.001)),
        (0.48, (0.176, 0.016, 0.005)),
        (0.69, (0.552, 0.105, 0.022)),
        (0.8, (0.615, 0.21, 0.076)),
    ],
)
link(m, ramp, 0, b, "Base Color")
grain(m, b, noise(m, 180), 0.0032, 0.66)
mat("Grated Parmesan", (0.895, 0.727, 0.418), 0.65, sss=0.19)
mat("Parsley", (0.029, 0.107, 0.009), 0.58, sss=0.08)
steel, bs = mat("Steel", (0.52, 0.553, 0.586), 0.349, 1.0)
bs.inputs["Anisotropic"].default_value = 0.35
grain(steel, bs, noise(steel, 310, -80, (1, 1, 0.04)), 0.00025, 0.27)
fork = cutlery(steel, stage)
porcelain, _ = mat("Ivory porcelain", (0.7, 0.68, 0.61), 0.405, coat=0.055)
blue, _ = mat("Cobalt enamel", (0.007, 0.036, 0.105), 0.42, coat=0.04)
profile = [(0.01, 0), (88, 0), (94, 0)] + [(r, 0.021 * (r - 94) ** 2) for r in range(95, 127)]
profile += [
    (128, 23.5),
    (129, 24.24),
    (129.5, 24.54),
    (130, 24.8),
    (131.5, 25.24),
    (132, 25.3),
    (133.4, 25.4),
    (134, 25.38),
    (135.3, 24.96),
    (136, 23.8),
    (135.4, 22.1),
    (127, 12),
    (90, -7),
    (0.01, -7),
]
ang = np.linspace(0, 2 * np.pi, 320, endpoint=False)
disc = np.array([np.stack((r * np.cos(ang), r * np.sin(ang), z + 0 * ang), axis=-1) for r, z in profile])
plate = geo("Ceramic • 272 mm", disc, tubes((1, *disc.shape))[:, ::-1], porcelain, stage)
plate.data.materials.append(blue)
for i, (r, _z) in enumerate(profile):
    if r in [129, 132]:
        for poly in plate.data.polygons[i * 320 : (i + 1) * 320]:
            poly.material_index = 1
sub = plate.modifiers.new("Glaze", "SUBSURF")
sub.levels = 2
sub.render_levels = 2
m, b = mat("Black walnut", (0.065, 0.024, 0.012), 0.66)
n = noise(m, 4, 0, (0.48, 3, 3))
ramp = palette(m, n, [(0.22, (0.024, 0.011, 0.006)), (0.50, (0.058, 0.037, 0.025)), (0.74, (0.105, 0.072, 0.048))])
pores = noise(m, 11, -410, (0.32, 12.5, 2))
wood = palette(m, pores, [(0.29, (0.14, 0.11, 0.08)), (0.55, (0.91, 0.79, 0.64)), (0.78, (1, 1, 0.97))], -575, -85)
link(m, multiply(m, ramp, wood, -227, 175, 0.6), 0, b, "Base Color")
grain(m, b, pores, 0.0047, 0.58)
bpy.ops.mesh.primitive_plane_add(size=90, location=(0, 0, -0.071))
table = bpy.context.object
table.name = "Walnut countertop"
table.rotation_euler.z = -0.42
table.data.materials.append(m)

decorate(stage, mat, node, link, noise, palette, grain)


def light(name, position, color, power, w, h, target=(0, 0, 0.4)):
    data = bpy.data.lights.new(name, "AREA")
    data.energy = power
    if name == "Reflected daylight":
        data.specular_factor = 0.16

    data.color = color
    data.shape = "RECTANGLE"
    data.size = w
    data.size_y = h
    ob = bpy.data.objects.new(name, data)
    if name == "Reflected daylight":
        ob.visible_glossy = False
    stage.objects.link(ob)
    ob.location = position
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


light("North window", (-3.65, 1.26, 3.45), (1, 0.937, 0.855), 530, 2.9, 3.65)
light("White bounce", (2.65, -2.5, 2.1), (0.91, 0.965, 1), 100, 3.4, 3.8)
light("Reflected daylight", (1.7, 3.8, 3.1), (1, 0.94, 0.85), 107, 3.2, 2.3)
bpy.ops.object.camera_add()
cam = bpy.context.object
cam.name = "Lens • editorial"
sc.camera = cam
cam.data.lens = 64
cam.data.dof.use_dof = True
cam.data.dof.aperture_fstop = 0.505


def view(angle, h, r, z, offset=0):
    a = math.radians(angle)
    cam.location = (math.sin(a) * r, -math.cos(a) * r, h)
    delta = Vector((offset, 0, z)) - cam.location
    cam.rotation_euler = delta.to_track_quat("-Z", "Y").to_euler()
    cam.data.dof.focus_distance = delta.length - 0.15


def frame(i):
    for ob in list(meal.objects):
        bpy.data.meshes.remove(ob.data, do_unlink=True)
    data = capture(i, mats, meal, os.getenv("DETAIL", "0") == "1")
    pose(fork, data)


if os.getenv("MOVIE"):
    sc.render.use_persistent_data = True
    sc.render.image_settings.compression = 8
    sc.cycles.adaptive_threshold = 0.026
    dest = out / "film"
    dest.mkdir(exist_ok=True)
    for k in range(worker, 116, workers):
        i = k + 1
        frame(i)
        l = min(1.0, max(0.0, (i - 56) / 22))
        u = l * l * (3 - 2 * l)
        t = (1 - math.cos(i * math.pi / 116)) * 0.5
        view(21 - 13 * t, 4.17 - 1.52 * t, 4.13 + 0.04 * t, 0.252 + 0.482 * u, -0.104 - 0.04 * t)
        cam.data.dof.focus_distance += 0.21 * (1 - u)
        sc.render.filepath = str(dest / f"{k:04d}.png")
        bpy.ops.render.render(write_still=True)
stills = [] if os.getenv("MOVIE") else os.getenv("VIEWS", "85,11,2.67,4.23,.713,-.135").split(";")
for j, rec in enumerate(stills):
    i, *args = map(float, rec.split(","))
    frame(int(i))
    view(*args)
    sc.render.filepath = str(out / (os.getenv("NAME", "test") + str(j) + ".png"))
    if os.getenv("SAVE"):
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
        sc.render.image_settings.color_depth = "16"
        sc["Source"] = "NeDO spaghetti • 300 strands • 768 morsels • 2048 tomato parcels"
        sc["Step"] = int(i) * 6
        sc["Scale"] = "1 Blender unit = 100 mm"
        sc.unit_settings.system = "METRIC"
        sc.unit_settings.scale_length = 0.1
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.spaces.active.overlay.show_overlays = False
                area.spaces.active.shading.color_type = "MATERIAL"
        bpy.context.preferences.filepaths.save_version = 0
        filename = sc.render.filepath
        sc.render.filepath = "//render/Spaghetti-"
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "Spaghetti.blend"), compress=True)
        sc.render.filepath = filename
    bpy.ops.render.render(write_still=True)
