# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A compliant glove drives a free brush through a water-filled ceramic basin."""

import math
import os
import sys
from pathlib import Path

import newton
import numpy as np
import scipy.interpolate as si
import warp as wp
from demo_clock import FPS, FrameStepper, rate
from scipy.spatial.transform import Rotation
from wash_glove import (
    WRIST,
    flat_glove,
    forearm_frame,
    glove,
    mount,
    net,
    normals,
    rotate_cuff,
    save_skin,
    triangles,
)

from newton_neural.examples.nedo_scene import finish, xform
from newton_neural.nedo import SolverNeDO

_, FACES, REGION, BLEND = glove()
SKIN = flat_glove()

HZ = rate(600)
DT = 1.0 / HZ
S = 0.007
H = 2.0 * S
M = 1000.0 * S**3
K = 315.0 / (64.0 * math.pi * H**3) * M
G = 45.0 * M / (math.pi * H**4)
BUNDLES = 120
SEG = 7
N = BUNDLES * SEG
NG = len(SKIN)
SLEEVE = 27 * 40
CUFF_MODULUS = float(os.getenv("CUFF_MODULUS", ".42"))
CUFF_BEND = float(os.getenv("CUFF_BEND", "3.4"))
assert np.all(REGION[:SLEEVE] >= 6) and np.all(REGION[SLEEVE:] < 6)
# Four fingers, 21 rings of 16 vertices each, from web to tip.
FINGER_START = int(np.flatnonzero(REGION == 1)[0])
assert np.array_equal(
    REGION[FINGER_START : FINGER_START + 4 * 21 * 16],
    np.repeat(np.arange(1, 5), 21 * 16),
)
BEND = 35.0
FIRST = N + NG
MB = 0.000108
MG = 0.000135
MASS = 0.173
GRIP = 0.14
COM = 0.18
R = 0.012
BOTTOM = 0.235
SLOPE = 0.58
ASPECT = 0.84
WARM = float(os.getenv("SCRUB_WARM", ".5"))
LEAD = 3.0
START = LEAD + 6.0
END = START + 7.0
DOCK_X = -0.075
DOCK_Y = -0.314
CUP_RIM = 0.392
COVER_Z = -0.018
PICK = CUP_RIM - COVER_Z + GRIP
POSES = 24


def schedule(clock):
    t = clock - START

    def ease(a, b):
        u = np.clip((t - a) / (b - a), 0, 1)
        return u * u * (3 - 2 * u)

    T = [
        0,
        0.35,
        1.35,
        1.75,
        2.1,
        2.52,
        2.96,
        3.4,
        3.84,
        4.27,
        4.66,
        5.08,
        5.52,
        5.87,
        6.65,
        7.0,
    ]
    xyz = (
        np.array(
            [
                [-26, 4, 498],
                [-24, 4, 498],
                [68, 3, 380],
                [111, 6, 379],
                [76, 77, 369],
                [15, 98, 378],
                [-46, 60, 332],
                [0, -49, 314],
                [63, -9, 326],
                [23, 67, 342],
                [-39, 78, 368],
                [-36, 90, 376],
                [68, 78, 377],
                [105, 0, 382],
                [-12, -5, 471],
                [-24, -5, 462],
            ]
        )
        * 0.001
    )
    head = si.PchipInterpolator(T, xyz)(t.clip(0, END))
    stroke = ease(1.3, 1.9) * (1 - ease(5.65, 6.1))
    head[:, 2] += 0.011 * np.sin(t * 16) * stroke
    angle = -0.41 + 0.12 * np.sin(4 * t) * stroke
    axis = np.stack([np.sin(angle), 0.13 * np.cos(t * 4.4) * stroke, np.cos(angle)], axis=1)
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    u = clock - LEAD
    grip = head + (COM + GRIP) * axis
    take = si.PchipInterpolator(
        [-1.0, 0.0, 0.78, 3.05, 3.55, 4.43, 4.72, 5.4, 6.0, 7.0],
        [
            [-0.224, DOCK_Y - 0.042, 0.623],
            [-0.224, DOCK_Y - 0.042, 0.623],
            [DOCK_X, DOCK_Y - 0.003, PICK],
            [DOCK_X, DOCK_Y, PICK],
            [DOCK_X, DOCK_Y, PICK + 0.068],
            [DOCK_X, DOCK_Y, 0.816],
            [-0.094, DOCK_Y, 0.830],
            [-0.143, -0.171, 0.841],
            *[np.array([-0.026, 0.004, 0.498]) + 0.32 * np.array([np.sin(-0.41), 0.0, np.cos(-0.41)])] * 2,
        ],
    )(u.clip(0, 6))
    a = -0.41 * ease(-1.48, -0.16)
    early = t < 0
    axis[early] = np.stack([np.sin(a), a * 0, np.cos(a)], 1)[early]
    grip[early] = take[early]
    return grip, axis, ease(-5.18, -3.08)


def initial():
    t = np.arange(round((WARM + END) * HZ) + 2) / HZ - WARM
    hand, axis, closure = schedule(t)
    origin = np.array([DOCK_X, DOCK_Y, CUP_RIM - COVER_Z])
    a = np.arange(BUNDLES)
    zz = -1.0 + (a + 0.5) * 1.95 / BUNDLES
    rho = np.sqrt(1.0 - zz**2)
    dirs = np.stack([rho * np.cos(2.4 * a), rho * np.sin(2.4 * a), zz], 1)
    local = (dirs[:, None, :] * np.linspace(0.016, 0.070, SEG)[None, :, None]).reshape(-1, 3)
    local[:, 2] -= COM
    frame, e, wr = mount(hand, axis)
    cuff = rotate_cuff(np.einsum("tji,tj->ti", frame, (e - wr) / 0.288))
    opened = glove(curl=0.075)[0]
    g = opened + BLEND[:, None] * ((opened - WRIST) @ cuff[0].T - (opened - WRIST))
    rest = np.vstack([local, SKIN])

    # Simple cubic water lattice, relaxed under gravity before recording.
    w = np.mgrid[-0.135:0.135:S, -0.11:0.11:S, 0.239:0.334:S].reshape(3, -1).T
    w = w[np.hypot(w[:, 0], w[:, 1] / ASPECT) < 0.05 + SLOPE * (w[:, 2] - BOTTOM)]
    return (
        hand,
        axis,
        rest,
        origin,
        np.vstack([origin + local, hand[0] + g @ frame[0].T, w]),
        cuff,
        closure,
    )


@wp.func
def shell(p: wp.vec3, v: wp.vec3, r: float, k: float, c: float, mu: float):
    xy = wp.vec3(p[0], p[1] / ASPECT, 0.0)
    l = wp.length(xy)
    u = wp.vec3(p[0], p[1] / (ASPECT * ASPECT), 0.0) / wp.max(0.0001, l)
    up = wp.vec3(0.0, 0.0, 1.0)
    n = wp.normalize(SLOPE * up - u)
    side = (l - 0.055 - SLOPE * (p[2] - BOTTOM)) / wp.length(SLOPE * up - u)
    foot = BOTTOM - p[2]
    if foot > side:
        n = up
    # The side ends at the top face, so bristles can also land on the rim.
    if 0.418 - p[2] < side:
        side = 0.418 - p[2]
        n = up
    depth = wp.max(foot, side) + r
    out = wp.vec3()
    if depth > 0.0:
        vn = wp.dot(v, n)
        vt = v - vn * n
        out = wp.max(0.0, k * depth - c * vn) * (n - mu * vt / (wp.length(vt) + 0.015))
    return out


@wp.kernel
def density(grid: wp.uint64, p: wp.array[wp.vec3], rho: wp.array[float]):
    i = wp.tid() + FIRST
    d = float(0.0)
    for j in wp.hash_grid_query(grid, p[i], H):
        if j >= FIRST:
            u = p[j] - p[i]
            w = wp.max(0.0, 1.0 - wp.dot(u, u) / (H * H))
            d += w * w * w
    rho[i] = K * d


@wp.func
def load(
    i: int,
    f: wp.vec3,
    point: wp.vec3,
    q: wp.transform,
    force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
):
    wp.atomic_add(force, 0, f)
    wp.atomic_add(torque, 0, wp.cross(point - wp.transform_get_translation(q), f))


@wp.kernel
def water(
    grid: wp.uint64,
    p: wp.array[wp.vec3],
    prev: wp.array[wp.vec3],
    rho: wp.array[float],
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    diagnostics: wp.array[float],
):
    i = wp.tid() + FIRST
    u = p[i]
    v = (u - prev[i]) / DT
    acc = wp.vec3(0.0, 0.0, -9.81) + shell(u, v, 0.0035, 970000.0, 550.0, 0.002)
    ai = wp.max(0.0, rho[i] - 970.0) / (rho[i] * rho[i])
    for j in wp.hash_grid_query(grid, u, H):
        d = u - p[j]
        r = wp.length(d)
        if r > 1.0e-7 and r < H:
            n = d / r
            w = 1.0 - r / H
            dv = v - (p[j] - prev[j]) / DT
            if j >= FIRST:
                aj = wp.max(0.0, rho[j] - 970.0) / (rho[j] * rho[j])
                acc += G * 12.0 * (ai + aj) * w * w * n - 2.0 * w * dv
            elif j < N:
                # The bundle repels water inside the rendered tuft radius.
                # 3.4 mm leaves a gap between 9 mm stations. Drag has the
                # longer SPH range and continues to act in that gap.
                a = wp.max(0.0034 - r, 0.0) * 14500.0 * n - 16.0 * w * w * dv
                acc += a
                wp.atomic_add(f, j, -M * a)
                wp.atomic_add(diagnostics, 3, M * wp.length(a))
    core = wp.vec3(0.0, 0.0, -COM)
    center = wp.transform_point(q[0], core)
    delta = u - center
    if wp.length(delta) < 0.021:
        vc = (center - wp.transform_point(old[0], core)) / DT
        normal = wp.normalize(delta)
        reaction = (
            M
            * wp.max(
                0.0,
                520000.0 * (0.021 - wp.length(delta)) - 240.0 * wp.dot(v - vc, normal),
            )
            * normal
        )
        load(i, -reaction, u, q[0], force, torque)
        acc += reaction / M
    wp.atomic_add(f, i, M * acc)


@wp.func
def sleeve_force(
    u: wp.vec3,
    v: wp.vec3,
    t: int,
    j: int,
    wrist: wp.array[wp.vec3],
    arm: wp.array[wp.mat33],
    shear: wp.array[wp.vec3],
    memory: wp.array[wp.vec3],
):
    # Position in the moving frame of the tapered Onyx forearm.
    local = wp.transpose(arm[t]) * (u - wrist[t])
    s = -local[2]
    # Piecewise-linear section of the shell. A smooth wrist covers the
    # smaller mechanical joint. Lengths are measured from the wrist.
    r = 0.0314
    center = 0.0
    slope = 0.0
    if s > 0.0455:
        r = 0.032232
        center = 0.00102
        slope = 0.105
        r += slope * (s - 0.0455)
        center -= 0.014 * (s - 0.0455)
    if s > 0.0818:
        slope = 0.128
        r = 0.036057 + slope * (s - 0.0818)
        center = 0.00051 + 0.0216 * (s - 0.0818)
    if s > 0.1526:
        slope = 0.161
        r = 0.045135 + slope * (s - 0.1526)
        center = 0.00204 + 0.037 * (s - 0.1526)
    d = wp.vec3(local[0] - center, local[1] / 0.912, wp.max(0.0, -s))
    overlap = r + 0.0023 - wp.length(d)
    f = wp.vec3()
    memory[j] = wp.vec3()
    if overlap > 0.0:
        direction = wp.normalize(d)
        n = arm[t] * wp.normalize(wp.vec3(direction[0], direction[1] / 0.912, direction[2] + slope))
        surface_v = (wrist[t + 1] + arm[t + 1] * local - u) / DT
        rel = v - surface_v
        vn = wp.dot(rel, n)
        normal = wp.max(0.0, 620.0 * overlap - 0.20 * vn)
        vt = rel - vn * n
        slip = shear[j] - n * wp.dot(n, shear[j]) + DT * vt
        trial = -145.0 * slip - 0.13 * vt
        ratio = wp.min(1.0, 0.72 * normal / (wp.length(trial) + 1.0e-7))
        memory[j] = ratio * slip
        f = n * normal + ratio * trial
    return f


@wp.func
def sleeve_bending(p: wp.array[wp.vec3], force: wp.array[wp.vec3], i: int, j: int):
    # Discrete bending along the sleeve and around each hoop. The denser
    # rolled bead has its own rest edges, separate from the thin wall.
    row = j // 40
    if row >= 1 and row < 26:
        axial = CUFF_BEND
        if row < 5:
            axial = 32.0
        if row >= 22:
            axial = 28.0
        curve = p[i - 40] + p[i + 40] - 2.0 * p[i]
        wp.atomic_add(force, i - 40, -axial * curve)
        wp.atomic_add(force, i + 40, -axial * curve)
        wp.atomic_add(force, i, 2.0 * axial * curve)
    a = i - 1
    b = i + 1
    if j % 40 == 0:
        a = i + 39
    if j % 40 == 39:
        b = i - 39
    curve = p[a] + p[b] - 2.0 * p[i]
    wp.atomic_add(force, a, -4.2 * curve)
    wp.atomic_add(force, b, -4.2 * curve)
    wp.atomic_add(force, i, 8.4 * curve)


@wp.func
def wrist_bending(p: wp.array[wp.vec3], f: wp.array[wp.vec3], i: int, j: int):
    # Continue bending across the wrist and the first palm rings.
    if j >= SLEEVE - 40 and j < SLEEVE + 120:
        curve = p[i - 40] + p[i + 40] - 2.0 * p[i]
        wp.atomic_add(f, i - 40, -38.0 * curve)
        wp.atomic_add(f, i + 40, -38.0 * curve)
        wp.atomic_add(f, i, 76.0 * curve)


@wp.func
def palm_support(u: wp.vec3, v: wp.vec3, src: wp.vec3, dst: wp.vec3, inner: wp.vec3, stiffness: float):
    deflect = u - dst
    relative = v - (dst - src) / DT
    gap = wp.dot(deflect, inner)
    vn = wp.dot(relative, inner)
    pressing = wp.max(0.0, 0.00024 - gap)
    normal = wp.max(0.0, stiffness * pressing - 0.15 * vn)
    sticking = -196.0 * (deflect - gap * inner) - 0.17 * (relative - vn * inner)
    spring = normal * inner + wp.min(1.0, 1.24 * normal / (wp.length(sticking) + 0.000001)) * sticking
    return spring


@wp.kernel
def solid(
    p: wp.array[wp.vec3],
    prev: wp.array[wp.vec3],
    rest: wp.array[wp.vec3],
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    hand: wp.array[wp.vec3],
    axis: wp.array[wp.vec3],
    clock: wp.array[int],
    mu: float,
    diag: wp.array[float],
    cuff: wp.array[wp.mat33],
    blend: wp.array[float],
    ns: wp.array[wp.vec3],
    pressure_trace: wp.array[float],
    shear: wp.array[wp.vec3],
    memory: wp.array[wp.vec3],
    poses: wp.array[wp.vec3],
    closure: wp.array[float],
    wr: wp.array[wp.vec3],
    arm: wp.array[wp.mat33],
):
    i = wp.tid()
    u = p[i]
    v = (u - prev[i]) / DT
    down = wp.vec3(0.0, 0.0, -9.81)
    if i == 0:
        wp.atomic_add(force, 0, MASS * down)
    # Integrate the circular splash guard against the annular cup rim.
    if i < 12:
        phi = float(i) * 0.5235987755982988
        sample = wp.vec3(0.089 * wp.cos(phi), 0.089 * wp.sin(phi), COVER_Z)
        pt = wp.transform_point(q[0], sample)
        dv = (pt - wp.transform_point(old[0], sample)) / DT
        indent = CUP_RIM - pt[2]
        if (
            indent > 0.0
            and indent < 0.019
            and wp.abs(wp.length(wp.vec2(pt[0] - DOCK_X, pt[1] - DOCK_Y)) - 0.089) < 0.005
        ):
            load_z = wp.max(0.0, 1400.0 * indent - 4.0 * dv[2])
            lateral = wp.vec3(dv[0], dv[1], 0.0)
            reaction = load_z * (wp.vec3(0.0, 0.0, 1.0) - 0.48 * lateral / (wp.length(lateral) + 0.003))
            load(i, reaction, pt, q[0], force, torque)
            wp.atomic_add(diag, 4, load_z)
    if i < N:
        anchor = wp.transform_point(q[0], rest[i])
        speed = (anchor - wp.transform_point(old[0], rest[i])) / DT
        b = i % SEG
        pull = wp.vec3()
        # The two root stations transmit bending moments. The rest of each
        # bundle has no target pose or spring to the hub.
        if b < 2:
            pull = 170.0 * (anchor - u) + 0.16 * (speed - v)
        load(i, -pull, anchor, q[0], force, torque)
        if b > 0:
            d = p[i - 1] - u
            n = wp.normalize(d)
            dv = (p[i - 1] - prev[i - 1]) / DT - v
            tension = 190.0 * (wp.length(d) - 0.009) * n + 0.059 * dv
            wp.atomic_add(f, i - 1, -tension)
            wp.atomic_add(f, i, tension)
        if b > 0 and b < SEG - 1:
            curv = p[i + 1] + p[i - 1] - 2.0 * u
            wp.atomic_add(f, i - 1, -24.0 * curv)
            wp.atomic_add(f, i + 1, -24.0 * curv)
            wp.atomic_add(f, i, 48.0 * curv)
        wall = shell(u, v, 0.0036, 370.0, 0.16, 0.49)
        if u[1] < -0.207:
            wall = wp.vec3()
            # Hollow ceramic cup. A rounded lip joins both vertical faces.
            radial_cup = wp.vec3(u[0] - DOCK_X, u[1] - DOCK_Y, 0.0)
            dist = wp.length(radial_cup)
            up = wp.vec3(0.0, 0.0, 1.0)
            sep = (dist - 0.089) * wp.normalize(radial_cup) + wp.max(u[2] - (CUP_RIM - 0.005), 0.0) * up
            depth_cup = 0.0086 - wp.length(sep)
            if depth_cup > 0.0:
                out = wp.normalize(sep)
                wall = out * wp.max(0.0, depth_cup * 370.0 - 0.16 * wp.dot(v, out))
            if u[2] < 0.026 and dist < 0.084:
                wall += up * wp.max(0.0, (0.026 - u[2]) * 340.0 - 0.18 * v[2])
        else:
            wp.atomic_add(diag, 0, wp.length(wall))
        wp.atomic_add(f, i, pull + wall + MB * down)
    else:
        t = clock[0]
        j = i - N
        wrist_bending(p, f, i, j)
        if j < SLEEVE:
            pressure_trace[j] = 0.0
            sleeve_bending(p, f, i, j)
            arm_force = sleeve_force(u, v, t, j, wr, arm, shear, memory)
            wp.atomic_add(f, i, arm_force + MG * down)
            return
        a = rest[i]
        dst = wp.vec3()
        src = wp.vec3()
        inner = wp.vec3()
        wrist = wp.vec3(-0.087, -0.018, 0.0)
        # A local, moving tangent plane approximates the inner hand at each
        # material sample. The hand can push the skin but cannot pull it.
        for h in range(2):
            z = axis[t + h]
            x = wp.normalize(wp.cross(wp.vec3(0.0, 1.0, 0.0), z))
            y = wp.cross(z, x)
            bq = blend[j]
            factor = closure[t + h]
            k = wp.min(POSES - 1, int(factor * float(POSES)))
            f0 = factor * float(POSES) - float(k)
            id0 = k * NG + j
            a = wp.lerp(poses[id0], poses[id0 + NG], f0)
            nn = wp.lerp(ns[id0], ns[id0 + NG], f0)
            n0 = wp.normalize((1.0 - bq) * nn + bq * (cuff[t + h] * nn))
            inner = x * n0[0] + y * n0[1] + z * n0[2]
            off = (1.0 - bq) * a + bq * (wrist + cuff[t + h] * (a - wrist))
            radial = wp.vec3(off[0], off[1], 0.0)
            pinch = wp.clamp((0.029 - wp.length(radial)) / 0.014, 0.0, 1.0)
            off -= factor * 0.0026 * pinch * wp.normalize(radial)
            target = hand[t + h] + x * off[0] + y * off[1] + z * off[2]
            if h == 0:
                src = target
            else:
                dst = target
        spring = palm_support(u, v, src, dst, inner, 248.0)
        pressure_trace[j] = 0.0
        memory[j] = wp.vec3()
        local = wp.transform_point(wp.transform_inverse(q[0]), u)
        # Extend the shaft contact continuously over the rounded handle end.
        # Sliding off the top matters in the zero-friction control.
        rel = wp.vec3(local[0], local[1], wp.max(local[2] - 0.222, 0.0))
        depth = R + 0.00212 - wp.length(rel)
        if depth > 0.0 and local[2] > -COM:
            n = wp.transform_vector(q[0], wp.normalize(rel))
            dv = v - (u - wp.transform_point(old[0], local)) / DT
            vn = wp.dot(dv, n)
            vt = dv - vn * n
            pressure = wp.max(0.0, 790.0 * depth - 0.21 * vn)
            slip = shear[j] - n * wp.dot(n, shear[j]) + DT * vt
            trial = -470.0 * slip - 0.16 * vt
            ratio = wp.min(1.0, mu * pressure / (wp.length(trial) + 0.000001))
            friction = ratio * trial
            memory[j] = ratio * slip
            pressure_trace[j] = pressure
            contact = pressure * n + friction
            spring += contact
            load(i, -contact, u, q[0], force, torque)
            wp.atomic_add(diag, 1, pressure)
            wp.atomic_add(diag, 2, -friction[2])
        wp.atomic_add(f, i, spring + MG * down)


@wp.kernel
def membrane(
    p: wp.array[wp.vec3],
    old: wp.array[wp.vec3],
    rest: wp.array[wp.vec3],
    links: wp.array2d[int],
    stiff: wp.array[float],
    f: wp.array[wp.vec3],
    offset: int,
):
    k = wp.tid()
    i = links[k, 0] + offset
    j = links[k, 1] + offset
    d = p[j] - p[i]
    n = wp.normalize(d)
    pressure = stiff[k] * (wp.length(d) - wp.length(rest[j] - rest[i])) + 0.008 * wp.dot(n, d - old[j] + old[i]) / DT
    wp.atomic_add(f, i, n * pressure)
    wp.atomic_add(f, j, -n * pressure)
    # Thin strips along the fingers resist sharp folds in compression.
    # This second difference acts only on free material nodes and preserves
    # force and torque. End the strips before the rounded fingertip.
    if k < 4 * 16 * 16:
        mid = offset + FINGER_START + (k // 256) * 336 + 16 + k % 256
        curvature = p[mid - 16] + p[mid + 16] - 2.0 * p[mid]
        wp.atomic_add(f, mid - 16, -BEND * curvature)
        wp.atomic_add(f, mid + 16, -BEND * curvature)
        wp.atomic_add(f, mid, 2.0 * BEND * curvature)


@wp.kernel
def tick(clock: wp.array[int]):
    clock[0] += 1


def glove_net(self):
    links, k = net(SKIN, FACES)
    self.links = wp.array(links)
    self.stiff = wp.array(
        k
        * np.where(
            links[:, 0] < 200,
            0.52,
            np.where(links[:, 0] < SLEEVE, CUFF_MODULUS, 0.24),
        ).astype("f")
    )


class Scrub(SolverNeDO):
    def __init__(self, m, rest, hand, axis, mu, cuff, closure):
        super().__init__(m, iterations=36, initialization="inertia-full")
        self.n = m.particle_count
        self.grid = wp.HashGrid(48, 48, 48, device=m.device)
        self.grid.reserve(self.n)
        self.rho = wp.zeros(self.n, dtype=float)
        self.clock = wp.zeros(1, dtype=int)
        self.diag = wp.zeros(5, dtype=float)
        self.hand, self.axis, self.rest = [wp.array(a.astype("f"), dtype=wp.vec3) for a in (hand, axis, rest)]
        self.mu = mu
        _, elbow, wr = mount(hand, axis)
        self.wr = wp.array(wr.astype("f"), dtype=wp.vec3)
        self.arm = wp.array(forearm_frame(elbow, wr).astype("f"), dtype=wp.mat33)
        self.cuff = wp.array(cuff.astype("f"), dtype=wp.mat33)
        self.blend = wp.array(BLEND.astype("f"))
        stages = [glove(curl=c)[0] for c in np.linspace(0.075, 1.0, POSES + 1)]
        self.ns = wp.array(np.vstack([normals(p, FACES) for p in stages]).astype("f"), dtype=wp.vec3)
        self.poses = wp.array(np.vstack(stages).astype("f"), dtype=wp.vec3)
        self.closure = wp.array(closure.astype("f"))
        self.load = wp.zeros(NG, dtype=float)
        self.shear = wp.zeros(NG, dtype=wp.vec3)
        self.memory = wp.zeros_like(self.shear)
        glove_net(self)

    def advance(self, a, b, ctrl):
        self.grid.build(a.particle_q, H)
        self.step(a, b, ctrl, None, DT)
        wp.copy(self.shear, self.memory)
        wp.launch(tick, 1, [self.clock])

    def _evaluate_forces(self, state_in, state_out, control, contacts, dt):
        super()._evaluate_forces(state_in, state_out, control, contacts, dt)
        self.diag.zero_()
        p = state_in.particle_q
        b = [
            state_in.body_q,
            self.body_q_prev,
            self.body_forces,
            self.body_torques,
            self.particle_forces,
        ]
        wp.launch(
            solid,
            FIRST,
            [
                p,
                self.particle_q_prev,
                self.rest,
                *b,
                self.hand,
                self.axis,
                self.clock,
                self.mu,
                self.diag,
                self.cuff,
                self.blend,
                self.ns,
                self.load,
                self.shear,
                self.memory,
                self.poses,
                self.closure,
                self.wr,
                self.arm,
            ],
        )
        wp.launch(
            membrane,
            len(self.stiff),
            [
                p,
                self.particle_q_prev,
                self.rest,
                self.links,
                self.stiff,
                self.particle_forces,
                N,
            ],
        )
        wp.launch(density, self.n - FIRST, [self.grid.id, p, self.rho])
        wp.launch(
            water,
            self.n - FIRST,
            [self.grid.id, p, self.particle_q_prev, self.rho, *b, self.diag],
        )


def run(root, mu, seconds):
    save_skin(root.with_name("glove.npz"), SKIN)
    wp.set_device("cuda:0")
    hand, axis, rest, origin, pos, cuff, closure = initial()
    print("water", len(pos) - FIRST, flush=True)
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    b.add_body(
        xform=xform(*origin, rotation=wp.quat_identity()),
        mass=MASS,
        inertia=wp.mat33(0.0032, 0.0, 0.0, 0.0, 0.0032, 0.0, 0.0, 0.0, 0.00005),
        lock_inertia=True,
    )
    for i, u in enumerate(pos):
        b.add_particle(
            pos=wp.vec3(*u),
            vel=wp.vec3(),
            mass=MB if i < N else MG if i < FIRST else M,
            radius=0.002,
        )
    model = finish(b)
    sim = Scrub(model, rest, hand, axis, mu, cuff, closure)
    a, z = model.state(), model.state()
    ctrl = model.control()

    def step(src, dst):
        sim.advance(src, dst, ctrl)

    clock = FrameStepper(step, a, z, HZ)
    clock.advance_steps(round(WARM * HZ))
    poses = []
    points = []
    loads = []
    skin_load = []

    for i in range(round(seconds * FPS) + 1):
        q = a.body_q.numpy()[0]
        p = a.particle_q.numpy()
        d = sim.diag.numpy()
        j = round(WARM * HZ) + i * (HZ // FPS)
        angle = Rotation.from_quat(q[3:]).as_matrix()[:, 2]
        slip = hand[j] - q[:3] - GRIP * angle
        if not i % 15:
            print(
                round(i / FPS, 3),
                "head",
                np.round(q[:3] - COM * angle, 3),
                "grip_mm",
                np.round(1000 * slip, 1),
                "load",
                np.round(d, 2),
                "water",
                np.round([p[FIRST:, 2].min(), p[FIRST:, 2].max()], 4),
                flush=True,
            )
        assert np.isfinite(p).all() and np.abs(p).max() < 2.0
        poses.append(q)
        points.append(p)
        loads.append(d)
        skin_load.append(sim.load.numpy())
        if i < round(seconds * FPS):
            clock.advance()
    assert sim.clock.numpy()[0] == j
    idx = slice(round(WARM * HZ), j + 1, HZ // FPS)
    np.savez(
        root,
        body=poses,
        closure=closure[idx],
        lead=LEAD,
        start=START,
        pos=points,
        loads=loads,
        hand=hand[idx],
        axis=axis[idx],
        rest=rest,
        fps=FPS,
        hz=HZ,
        mu=mu,
        n=N,
        seg=SEG,
        skin_load=skin_load,
        skin_tri=triangles(FACES),
        region=REGION,
        first=FIRST,
        com=COM,
        grip=GRIP,
    )


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        float(os.getenv("MU", ".86")),
        float(os.getenv("SECONDS_SIM", str(END))),
    )
