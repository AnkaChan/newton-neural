"""Closed triangle meshes for kinematic colliders, and smooth rigid motions for them.

Every mesh is watertight with outward faces: the body contact query finds the sign of the
distance by ray parity, per connected component.
"""

import math

import numpy as np


def box(half):
    """Axis-aligned box with half extents ``half`` [3]."""
    half = np.asarray(half, float)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * half
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return corners, faces


def sphere(radius, level=2):
    """Icosphere."""
    t = (1 + math.sqrt(5)) / 2
    vertices = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
             [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
             [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    vertices = [np.asarray(v, float) / math.sqrt(1 + t * t) for v in vertices]
    for _ in range(level):
        middle, refined = {}, []

        def midpoint(a, b):
            key = (min(a, b), max(a, b))
            if key not in middle:
                point = vertices[a] + vertices[b]
                vertices.append(point / np.linalg.norm(point))
                middle[key] = len(vertices) - 1
            return middle[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            refined += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        faces = refined
    return radius * np.asarray(vertices), np.asarray(faces)


def capsule(radius, half_length, segments=16, rings=5):
    """Capsule along the y axis; ``half_length`` 0 gives a sphere. ``rings`` per hemisphere."""
    return _revolve([(radius * math.sin(a), half_length * side + radius * math.cos(a) * side)
                     for side in (1, -1)
                     for a in (np.linspace(0, math.pi / 2, rings + 1)[1:] if side == 1
                               else np.linspace(math.pi / 2, 0, rings + 1)[:-1])],
                    half_length + radius, segments)


def cylinder(radius, half_length, segments=20):
    """Cylinder along the y axis with flat caps."""
    return _revolve([(radius, half_length), (radius, -half_length)], half_length, segments)


def _revolve(profile, pole, segments):
    """Surface of revolution about y. ``profile`` lists (radius, y) from top to bottom, poles excluded."""
    angles = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    vertices = [[0.0, pole, 0.0]]
    for radius, height in profile:
        vertices += [[radius * math.cos(a), height, radius * math.sin(a)] for a in angles]
    vertices.append([0.0, -pole, 0.0])
    faces, last = [], len(vertices) - 1
    for k in range(segments):
        j = (k + 1) % segments
        faces.append([0, 1 + j, 1 + k])
        for ring in range(len(profile) - 1):
            a, b = 1 + ring * segments, 1 + (ring + 1) * segments
            faces += [[a + k, a + j, b + j], [a + k, b + j, b + k]]
        base = 1 + (len(profile) - 1) * segments
        faces.append([last, base + k, base + j])
    return np.asarray(vertices), np.asarray(faces)


def random_rotation(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def unit(rng, horizontal=False):
    v = rng.normal(size=3)
    if horizontal:
        v[1] = 0
    return v / np.linalg.norm(v)


def frame(normal):
    """Right-handed orthonormal rows (first, second, normal)."""
    normal = normal / np.linalg.norm(normal)
    helper = np.array([1.0, 0, 0]) if abs(normal[0]) < 0.9 else np.array([0, 0, 1.0])
    first = np.cross(helper, normal)
    first /= np.linalg.norm(first)
    return np.stack((first, np.cross(normal, first), normal))


def rotations(axis, angles):
    """Rotation matrices [T, 3, 3] about a unit axis (Rodrigues)."""
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    angles = np.asarray(angles)[:, None, None]
    return np.eye(3) + np.sin(angles) * k + (1 - np.cos(angles)) * (k @ k)


def profile(rng, times, kind=None):
    """Distance travelled at unit top speed: smooth s(t), s(0) = 0, |ds/dt| <= 1."""
    duration = max(float(times[-1]), 1e-6)
    kind = kind or ("constant", "start", "stop", "swing")[int(rng.integers(4))]
    if kind == "constant":
        return times.copy()
    if kind == "swing":
        rate = 2 * math.pi * rng.uniform(1.0, 6.0)                    # 1 to 6 Hz
        phase = rng.uniform(0, 2 * math.pi)
        return (np.sin(rate * times + phase) - math.sin(phase)) / rate
    ramp = rng.uniform(0.2, 1.0) * duration
    if kind == "start":                                               # from rest
        return np.where(times < ramp, times ** 2 / (2 * ramp), times - ramp / 2)
    return np.where(times < ramp, times - times ** 2 / (2 * ramp), ramp / 2)   # to rest


def limit(distance, cap):
    """Smooth saturation: follows ``distance`` first, never exceeds ``cap``."""
    return cap * np.tanh(distance / cap)


def log_uniform(rng, low, high):
    return math.exp(rng.uniform(math.log(low), math.log(high)))
