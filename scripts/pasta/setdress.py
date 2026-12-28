"""Model tabletop props for the ragù portrait. These sit outside the simulation."""

import bpy
import numpy as np
from geometry import S, geo


def decorate(stage, mat, node, link, noise, palette, grain):
    rng = np.random.default_rng(374)
    # Striped, folded napkin with woven cotton.
    m, b = mat("Linen • indigo", (0.013, 0.065, 0.09), 0.82)
    b.inputs["Sheen Weight"].default_value = 0.22
    c = node(m, "TexCoord", -1200, 410)
    s = node(m, "SeparateXYZ", -860, 420)
    link(m, c, "Generated", s, 0)
    stops = [(0, (0.009, 0.045, 0.066)), (1, (0.009, 0.045, 0.066))]
    for lo, hi in [(0.055, 0.067), (0.081, 0.128), (0.142, 0.153), (0.84, 0.856), (0.88, 0.9)]:
        stops += [(lo, (0.57, 0.48, 0.32)), (hi, (0.009, 0.045, 0.066))]
    ramp = palette(m, s, stops)
    ramp.color_ramp.interpolation = "CONSTANT"
    link(m, ramp, 0, b, "Base Color")
    grain(m, b, noise(m, 480, -260), 0.002, 0.57)
    x, y = np.meshgrid(np.linspace(0, 1, 132), np.linspace(-1, 1, 90))
    u = 104 * x + 2 * np.sin(5 * x + y * 4)
    h = (
        5
        + 1.6 * np.cos(24 * x + y * 4)
        + 0.48 * np.cos(72 * x + 2 * y)
        + 4 * np.sin(y + 2) ** 2 * np.sin(13 * x + y) ** 2
    )
    h += 5 * np.exp(-((x - 0.19 - y * 0.1) ** 2) / 0.001) + 7 * np.exp(-((x - 0.74 + y * 0.06) ** 2) / 0.003)
    linen = geo(
        "Linen napkin", np.stack((u, 192 * y, h), -1), np.stack([i.ravel() for i in grid(x.shape)], -1), m, stage
    )
    linen.location = (1.34, 0.40, -0.07)
    linen.rotation_euler.z = -0.37
    linen.modifiers.new("Folded hem", "SOLIDIFY").thickness = 0.053
    # Fresh basil with bowed edges and raised veins.
    basil, b = mat("Basil", (0.026, 0.13, 0.004), 0.60, sss=0.14)
    ramp = palette(basil, noise(basil, 83, 320), [(0.15, (0.006, 0.033, 0.001)), (0.78, (0.089, 0.249, 0.007))])
    link(basil, ramp, 0, b, "Base Color")
    grain(basil, b, noise(basil, 321, -220), 0.002, 0.22)
    vein, _ = mat("Leaf vein", (0.125, 0.24, 0.02), 0.48)

    def line(name, points, width, material):
        data = bpy.data.curves.new(name, "CURVE")
        data.dimensions = "3D"
        data.bevel_depth = width * S
        data.bevel_resolution = 2
        spline = data.splines.new("POLY")
        spline.points.add(len(points) - 1)
        for i, p in enumerate(points):
            spline.points[i].co = (*np.multiply(p, S), 1)
            spline.points[i].radius = 1 - 0.78 * i / len(points)
        ob = bpy.data.objects.new(name, data)
        stage.objects.link(ob)
        data.materials.append(material)

    def herb(x, y, z, length, ang, tilt):
        t, u = np.meshgrid(np.linspace(0.001, 0.999, 50), np.linspace(-1, 1, 25))

        def point(t, u):
            w = np.sin(t * np.pi) ** 0.72
            dx = t * length
            dy = length * (0.31 * w * u * (1 - 0.46 * (t - 0.5)) + 0.045 * np.sin(5 * t))
            h = (
                z
                + tilt * t
                + length * w * (0.215 - 0.096 * u**2 - 0.036 * abs(u) + 0.009 * np.cos(31 * t - 5 * abs(u)))
            )
            return np.stack(
                (x + dx * np.cos(ang) - dy * np.sin(ang), y + dx * np.sin(ang) + dy * np.cos(ang), h), axis=-1
            )

        geo("Sweet basil", point(t, u), np.stack([i.ravel() for i in grid(t.shape)], -1), basil, stage)
        w = np.linspace(0, 1, 24)
        line("Midrib", point(w, w * 0) + np.array([0, 0, 0.03]), 0.26, vein)
        for f in [0.17, 0.31, 0.45, 0.59, 0.73]:
            for sign in [-1, 1]:
                line("Vein", point(f + 0.197 * w**1.5, sign * w * 0.9) + np.array([0, 0, 0.03]), 0.095, vein)

    def sprig(x, y, z, rot):
        for a, l, h in [(-1.6, 32, 1), (1.6, 38, 3), (0.91, 35, 6), (-0.58, 43, 2), (0.18, 22, 10)]:
            herb(x, y, z, l, a + rot, h)

    sprig(-152, 86, -6, 3.8)
    sprig(-141, 113, -5, 2.1)
    sprig(165, 136, 6, 0.22)

    red, b = mat("Cherry tomato", (0.324, 0.018, 0.006), 0.50, coat=0.02, sss=0.17)
    grain(red, b, noise(red, 129), 0.00068, 0.23)
    for i, (x, y, r) in enumerate([(-162, 107, 15), (-193, 91, 17), (-138, 150, 17)]):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=48, ring_count=32, radius=S * r, location=(x * S, y * S, (r - 7) * S)
        )
        ob = bpy.context.object
        ob.name = "Cherry tomato"
        ob.data.materials.append(red)
        ob.scale = (1.05, 0.99, 1)
        for p in ob.data.polygons:
            p.use_smooth = True
        for a in range(6):
            w = np.linspace(0, 1, 16)
            d = a * np.pi / 3 + i
            rr = w * r * 0.72
            pts = np.stack(
                (x + rr * np.cos(d), y + rr * np.sin(d), 2 * r - 7.1 + r * (0.08 * np.sin(w * 4) - 0.214 * w**2)), -1
            )
            line("Calyx", pts, 1.24, basil)
        line("Stem", np.array([[x, y, 2 * r - 7], [x + 2, y, 2 * r - 1], [x + 5, y + 1, 2 * r + 1]]), 1.4, basil)
    line(
        "Tomato truss",
        np.array(
            [[-209, 122, 22], [-186, 106, 38], [-172, 107, 39], [-157, 108, 32], [-144, 126, 37], [-133, 151, 35]]
        ),
        1.83,
        basil,
    )
    line("Branch", np.array([[-186, 106, 38], [-184, 99, 36], [-188, 92, 35]]), 1.15, basil)
    # Peppercorns on the table.
    pepper, b = mat("Cracked pepper", (0.018, 0.007, 0.003), 0.64)
    grain(pepper, b, noise(pepper, 220), 0.003, 0.57)
    for x, y, z in [(128, -89, -7), (-159, 4, -7), (99, 166, -7)]:
        for _i in range(10):
            px, py = rng.normal((x, y), (13, 11))
            if np.hypot(px, py) < 140:
                continue
            r = rng.uniform(1.3, 2.45)
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=r * S, location=(px * S, py * S, (z + r) * S))
            bpy.context.object.name = "Black pepper"
            bpy.context.object.data.materials.append(pepper)


def grid(shape):
    a = np.arange(np.prod(shape)).reshape(shape)[:-1, :-1]
    return a, a + 1, a + 1 + shape[1], a + shape[1]
