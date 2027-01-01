# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Original kneeling service humanoid. Local forward is X, up is Z."""

import numpy as np
from atelier import (
    TAU,
    X,
    Y,
    Z,
    ball,
    bez,
    disc,
    empty,
    mat,
    rod,
    rubber,
    sections,
    steel,
    torus,
    tube,
    unit,
)
from mathutils import Matrix

white = mat("Pearl enamel", "F3F3EF", 0.10, 0.23)
black = mat("Joint boot", "15171B", 0.09, 0.36)
trim = mat("PVD graphite", "34383E", 0.78, 0.29)
smoke = mat("Obsidian face shield", "07090C", 0.18, 0.164)
ceramic = mat("Porcelain composite", "DEE0DF", 0.19, 0.25)
smoke.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.16


def locate(ob, p, rot):
    ob.location = p
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Matrix(rot).to_quaternion()


def basis(z):
    z = unit(z)
    x = unit(np.cross(Y if abs(z[1]) < 0.98 else X, z))
    return np.column_stack([x, np.cross(z, x), z])


def body(name, profile, m, parent, power=1.0, axis=Z):
    # Section offsets and superellipse exponent allow a flattened front and tapered back.
    ang = np.arange(64) * TAU / 64

    def shape(a):
        return np.sign(a) * np.abs(a) ** power

    rings = []
    for h, rx, ry, c in profile:
        ring = np.stack(
            [
                c + rx * shape(np.cos(ang)),
                ry * shape(np.sin(ang)),
                np.full(len(ang), h),
            ],
            1,
        )
        rings.append(ring @ basis(axis).T)
    return sections(name, rings, m, parent)


def joint(p, r, parent, axis=Y):
    ball(p, [r * 0.98, r * 0.93, r], black, parent)
    disc(p, r * 0.72, r * 1.58, trim, parent, axis)
    for sign in (-1, 1):
        a = sign * axis
        disc(p + a * r * 0.796, r * 0.665, 0.004, black, parent, axis)
        torus(p + a * r * 0.817, r * 0.488, r * 0.016, trim, parent, axis, n=48)
        disc(p + a * r * 0.815, r * 0.426, 0.003, trim, parent, axis)
        disc(p + a * r * 0.839, r * 0.315, 0.002, black, parent, axis)
        for t in np.arange(4) * np.pi / 2 + 0.5:
            loc = p + a * r * 0.834 + r * 0.57 * (np.cos(t) * X + np.sin(t) * Z)
            disc(loc, 0.0018, 0.0014, steel, parent, axis, n=10)


def shell(name, a, b, r, parent):
    length = np.linalg.norm(b - a)
    ob = empty(name, parent=parent)
    locate(ob, a, basis(b - a))
    disc(0.49 * length * Z, r * 0.51, length * 0.945, black, ob, Z)
    for h, k, m in [
        (0.116, 0.69, trim),
        (0.135, 0.7, black),
        (0.844, 0.56, trim),
        (0.873, 0.55, black),
        (0.895, 0.52, trim),
    ]:
        disc(h * length * Z, r * k, 0.013, m, ob, Z)
    if "Thigh" in name:
        profile = [
            (0.084, 0.53, 0),
            (0.098, 0.80, 0),
            (0.152, 0.99, 0.01),
            (0.24, 1.04, 0.02),
            (0.4, 1.0, 0.04),
            (0.58, 0.88, 0.065),
            (0.736, 0.735, 0.085),
            (0.853, 0.671, 0.091),
            (0.873, 0.605, 0.083),
        ]
    elif "Shin" in name:
        profile = [
            (0.11, 0.62, 0),
            (0.128, 0.799, 0),
            (0.185, 0.963, -0.01),
            (0.315, 1.0, -0.08),
            (0.44, 0.94, -0.11),
            (0.605, 0.754, -0.05),
            (0.747, 0.635, 0.003),
            (0.862, 0.57, 0.018),
            (0.898, 0.544, 0.018),
        ]
    elif "Upper" in name:
        profile = [
            (0.083, 0.61, 0),
            (0.105, 0.812, 0),
            (0.138, 0.956, 0),
            (0.22, 0.998, 0),
            (0.38, 0.967, -0.05),
            (0.59, 0.87, -0.09),
            (0.738, 0.731, -0.06),
            (0.845, 0.69, -0.02),
            (0.86, 0.64, 0),
        ]
    else:
        profile = [
            (0.10, 0.58, 0),
            (0.113, 0.705, 0),
            (0.16, 0.88, 0),
            (0.239, 0.995, 0.05),
            (0.35, 0.994, 0.065),
            (0.47, 0.885, 0.04),
            (0.716, 0.707, 0.01),
            (0.842, 0.632, 0.02),
            (0.86, 0.603, 0.02),
        ]

    def path(t, angle):
        f, k, o = t
        return np.array([r * (o + k * np.cos(angle)), r * 0.912 * k * np.sin(angle), f * length])

    body(
        name + " shell",
        [(f * length, r * k, r * 0.912 * k, r * o) for f, k, o in profile],
        white,
        ob,
        0.97,
    )
    for angle in (-2.46, 2.46):
        tube(np.stack([path(t, angle) for t in profile]), 0.00095, trim, ob, 8)
    if "Upper" in name or "Thigh" in name:
        for j in (1, 6):
            v = path(profile[j], -2.46)
            disc(v, 0.0028, 0.002, trim, ob, unit(np.array([-0.78, -0.63, 0])), 16)
    for h, k in [(0.848, 0.685), (0.863, 0.65)]:
        if "Upper" in name:
            torus(h * length * Z, k * r, 0.0011, trim, ob, Z, n=40)
    return ob


def shoe(name, foot, rotation, parent):
    ob = empty(name, parent=parent)
    locate(ob, foot, rotation)
    body(
        "Sole",
        [
            (-0.073, 0.115, 0.052, 0.054),
            (-0.071, 0.127, 0.056, 0.055),
            (-0.064, 0.131, 0.057, 0.055),
            (-0.052, 0.131, 0.057, 0.055),
            (-0.047, 0.128, 0.054, 0.054),
        ],
        rubber,
        ob,
        0.64,
    )
    body(
        "Instep",
        [
            (-0.051, 0.13, 0.055, 0.055),
            (-0.043, 0.13, 0.055, 0.055),
            (-0.035, 0.126, 0.055, 0.053),
            (-0.026, 0.108, 0.053, 0.041),
            (-0.018, 0.086, 0.051, 0.023),
            (-0.004, 0.068, 0.048, 0.009),
            (0.014, 0.055, 0.045, 0),
            (0.023, 0.05, 0.042, 0),
        ],
        white,
        ob,
        0.72,
    )
    disc(0.019 * Z, 0.044, 0.024, black, ob, Z)
    for x in np.linspace(-0.034, 0.137, 8):
        rod([x, -0.039, -0.073], [x, 0.039, -0.073], 0.0016, trim, ob, 10)


def face(parent):
    head = empty("Head", parent=parent)
    # A single curved lens extends down to the chin. Separate inset occipital cover.
    body(
        "Visor",
        [
            (0.004, 0.029, 0.037, 0.036),
            (0.009, 0.044, 0.046, 0.039),
            (0.021, 0.062, 0.060, 0.036),
            (0.045, 0.079, 0.071, 0.029),
            (0.076, 0.097, 0.083, 0.018),
            (0.111, 0.108, 0.087, 0.009),
            (0.143, 0.108, 0.086, 0.006),
            (0.172, 0.098, 0.079, 0.004),
            (0.19, 0.084, 0.071, 0.003),
            (0.208, 0.066, 0.059, 0.002),
            (0.22, 0.045, 0.042, 0),
            (0.227, 0.019, 0.019, 0),
            (0.2285, 0.003, 0.003, 0),
        ],
        smoke,
        head,
        0.88,
    )
    # Louvred backplate and a dark gasket around the rear skull.
    mount = empty("Rear skull", parent=head)
    locate(mount, [-0.028, 0, 0.117], basis(-X + 0.2 * Z))
    body(
        "Gasket",
        [
            (0.006, 0.095, 0.077, 0),
            (0.016, 0.095, 0.079, 0),
            (0.033, 0.087, 0.074, 0),
            (0.057, 0.072, 0.062, 0),
            (0.077, 0.037, 0.039, 0),
            (0.081, 0.01, 0.01, 0),
        ],
        black,
        mount,
    )
    body(
        "Cranium",
        [
            (0.021, 0.091, 0.077, 0),
            (0.025, 0.092, 0.078, 0),
            (0.038, 0.088, 0.074, 0),
            (0.055, 0.078, 0.067, 0),
            (0.073, 0.057, 0.054, 0),
            (0.081, 0.041, 0.039, 0),
            (0.086, 0.024, 0.023, 0),
            (0.088, 0.003, 0.003, 0),
        ],
        trim,
        mount,
    )
    for s in (-1, 1):
        for j in range(5):
            a = 0.036 + 0.0046 * j
            tube(
                np.array(
                    [
                        [-0.046, s * (0.064 + 0.002 * j), a + 0.006],
                        [-0.062, s * (0.054 + 0.002 * j), a + 0.012],
                        [-0.078, s * (0.045 + 0.002 * j), a + 0.018],
                    ]
                ),
                0.0014,
                black,
                head,
                8,
            )
    for s in (-1, 1):
        a = np.array(
            [
                [-0.05, s * 0.065, 0.054],
                [-0.038, s * 0.078, 0.081],
                [-0.033, s * 0.084, 0.112],
                [-0.034, s * 0.082, 0.143],
                [-0.04, s * 0.072, 0.173],
                [-0.046, s * 0.055, 0.191],
            ]
        )
        tube(a, 0.0012, trim, head, 10)
    return head


def chassis():
    root = empty("Onyx")
    pelvis = np.array([-0.715, 0.068, 0.462])
    lower = empty("Pelvic assembly", pelvis, root)
    body(
        "Pelvis",
        [
            (-0.089, 0.06, 0.105, 0),
            (-0.059, 0.086, 0.136, 0),
            (0.005, 0.102, 0.135, 0),
            (0.063, 0.095, 0.117, 0),
            (0.087, 0.084, 0.096, 0),
        ],
        black,
        lower,
        0.74,
    )
    for s, name in [(-1, "R"), (1, "L")]:
        hip = pelvis + 0.108 * s * Y
        if s == 1:
            knee = np.array([-0.343, 0.213, 0.447])
            foot = np.array([-0.388, 0.217, 0.092])
            rest = knee + np.array([0.008, 0, 0.103])
            rotation = np.eye(3)
        else:
            knee = np.array([-0.644, -0.109, 0.091])
            foot = np.array([-1.005, -0.137, 0.206])
            rotation = basis(X)
        joint(hip, 0.081, root)
        disc(hip + Y * s * 0.058, 0.071, 0.045, white, root, Y)
        disc(hip + Y * s * 0.081, 0.057, 0.006, black, root, Y)
        disc(hip + Y * s * 0.085, 0.051, 0.003, trim, root, Y)
        disc(hip + Y * s * 0.087, 0.046, 0.004, black, root, Y)
        for t in np.arange(6) * TAU / 6:
            disc(
                hip + Y * s * 0.0895 + 0.037 * (np.sin(t) * Z + np.cos(t) * X),
                0.0025,
                0.001,
                trim,
                root,
                Y,
                12,
            )
        shell("Thigh " + name, hip, knee, 0.082, root)
        joint(knee, 0.067, root)
        shell("Shin " + name, knee, foot, 0.064, root)
        joint(foot, 0.041, root)
        shoe("Foot " + name, foot, rotation, root)
    chest = empty("Thorax", parent=root)
    body(
        "Flexible trunk",
        [
            (0.018, 0.105, 0.106, 0),
            (0.071, 0.098, 0.106, 0),
            (0.113, 0.09, 0.093, 0),
            (0.165, 0.079, 0.084, 0),
            (0.231, 0.078, 0.101, 0),
            (0.3, 0.095, 0.135, 0),
        ],
        black,
        chest,
        0.8,
    )
    for j in range(8):
        h = 0.084 + j * 0.014
        u = 0.085 + 0.009 * ((h - 0.155) / 0.074) ** 2
        body(
            "Joint seal",
            [
                (h, u, u + 0.004, 0),
                (h + 0.004, u + 0.001, u + 0.005, 0),
                (h + 0.006, u, u + 0.004, 0),
            ],
            rubber,
            chest,
            0.84,
        )
    body(
        "Sternum",
        [
            (0.202, 0.078, 0.086, 0.014),
            (0.21, 0.089, 0.092, 0.016),
            (0.23, 0.092, 0.106, 0.017),
            (0.265, 0.096, 0.123, 0.018),
            (0.32, 0.107, 0.145, 0.017),
            (0.374, 0.122, 0.166, 0.014),
            (0.417, 0.121, 0.170, 0.007),
            (0.452, 0.111, 0.16, 0.001),
            (0.47, 0.101, 0.144, -0.005),
            (0.487, 0.082, 0.102, -0.007),
            (0.491, 0.065, 0.074, -0.005),
        ],
        white,
        chest,
        0.79,
    )
    for s in (-1, 1):
        tube(
            bez(
                [-0.048, 0.092 * s, 0.242],
                [-0.067, 0.109 * s, 0.321],
                [-0.09, 0.145 * s, 0.372],
                [-0.063, 0.139 * s, 0.453],
            ),
            0.002,
            trim,
            chest,
            10,
        )
        for j in range(5):
            rod(
                [-0.084, 0.099 * s, 0.32 + j * 0.009],
                [-0.063, 0.123 * s, 0.323 + j * 0.009],
                0.002,
                trim,
                chest,
                10,
            )
        shoulder = 0.411 * Z + 0.184 * s * Y
        joint(shoulder, 0.072, chest)
        disc(shoulder + s * 0.052 * Y, 0.066, 0.016, black, chest, Y)
        cap = empty("Deltoid", parent=chest)
        locate(cap, shoulder, basis(s * Y))
        body(
            "Shoulder shield",
            [
                (0.034, 0.078, 0.077, 0),
                (0.041, 0.08, 0.079, 0),
                (0.055, 0.075, 0.075, 0),
                (0.068, 0.063, 0.062, 0),
                (0.078, 0.046, 0.043, 0),
                (0.082, 0.029, 0.027, 0),
                (0.085, 0.003, 0.003, 0),
            ],
            white,
            cap,
        )
        body(
            "Joint socket",
            [
                (0.070, 0.061, 0.061, 0),
                (0.079, 0.056, 0.056, 0),
                (0.085, 0.048, 0.048, 0),
                (0.089, 0.035, 0.035, 0),
                (0.092, 0.012, 0.012, 0),
            ],
            black,
            cap,
        )
        torus(0.083 * Z, 0.051, 0.0016, trim, cap, Z)
        for t in np.arange(4) * TAU / 4 + 0.785:
            disc(
                0.090 * Z + 0.03 * (np.cos(t) * X + np.sin(t) * Y),
                0.002,
                0.002,
                trim,
                cap,
                Z,
                12,
            )
    # Ribbed bellows and external cable conduits between the collar and skull.
    body(
        "Neck",
        [
            (0.472, 0.075, 0.073, 0),
            (0.491, 0.064, 0.064, 0),
            (0.505, 0.057, 0.056, 0),
            (0.537, 0.049, 0.048, 0),
            (0.575, 0.044, 0.043, 0),
            (0.625, 0.045, 0.044, 0),
        ],
        black,
        chest,
    )
    for j in range(7):
        torus((0.508 + j * 0.009) * Z, 0.054 - 0.00165 * j, 0.0026, trim, chest, Z, n=48)
    for a in np.linspace(1.05, 5.23, 11):
        u = X * np.cos(a) + Y * np.sin(a)
        tube(
            bez(
                0.481 * Z + 0.063 * u,
                0.513 * Z + 0.056 * u,
                0.53 * Z + 0.046 * u,
                0.595 * Z + 0.042 * u,
            ),
            0.0042,
            black,
            chest,
            10,
        )
    head = face(root)
    return root, pelvis, chest, head, rest
