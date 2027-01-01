# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Left hand motion and contact on the inside of the glove."""

import numpy as np
import warp as wp
from demo_clock import FPS
from scipy.spatial.transform import Rotation
from scipy.special import softmax
from scrub import (
    DT,
    MG,
    SLEEVE,
    palm_support,
    schedule,
    sleeve_bending,
    sleeve_force,
    wrist_bending,
)
from wash_glove import WRIST, X, Y, Z, glove, rotate_cuff, unit

PIVOT = np.array([0.158, 0.0, 0.460])
STOP = float(np.pi / 2 + np.arcsin(0.085))


# Keep both hands still for 0.35 s, then reach from above the knee
# before inserting the fingertips underneath the seat.
REACH = 0.90


def motion(t):
    t = t - REACH

    def ease(a, b):
        u = np.clip((t - a) / (b - a), 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    a = STOP * ease(0.62, 2.1)
    # Plan the wrist path from the relaxed finger envelope only.
    # Contact is evaluated on the dynamic membrane in scrub_lid.
    p, _, region, _ = glove(curl=0.13)
    frame = np.column_stack([X, Z, Y])
    reach = Rotation.from_rotvec(-0.94 * (1 - ease(0.78, 1.85))[:, None] * Z).as_matrix() @ frame
    normal = np.stack([np.sin(a), a * 0, np.cos(a)], axis=1)
    lever = np.stack([-np.cos(a), a * 0, np.sin(a)], axis=1)

    tips = []
    heights = []
    local = np.einsum("tji,tj->ti", reach, normal)
    for j in [1, 2, 3, 4]:
        pts = p[region == j]
        # Blend the support location across neighboring vertices. Switching
        # the winning vertex abruptly would jerk the prescribed wrist.
        proj = local @ pts.T
        heights.append(proj.max(1))
        tip = softmax(proj / 0.0009, axis=1) @ pts
        tips.append(np.einsum("tij,tj->ti", reach, tip))
    tips = np.stack(tips, axis=1)
    distance = np.max(heights, axis=0)
    offset = -0.013 - distance - 0.0020 * (1 - ease(0.19, 0.62)) + 0.0015 * ease(0.49, 0.65)
    center = PIVOT + 0.238 * lever + (0.158 - 0.012 * ease(0.79, 1.56))[:, None] * Y
    support = tips[:, :2].mean(axis=1)
    palm = center - support + (offset + (normal * support).sum(1))[:, None] * normal
    palm += 0.062 * (1 - ease(0.03, 0.45))[:, None] * Y
    approach = ease(0.35 - REACH, 0.04)
    palm += (1 - approach)[:, None] * np.array([-0.210, 0.049, 0.143])
    palm += (4 * approach * (1 - approach))[:, None] * np.array([0, 0.037, 0.022])
    end = palm[-1].copy()
    palm += (np.array([-0.255, 0.369, 0.693]) - end) * ease(2.07, 2.64)[:, None]
    palm += (np.array([-0.323, 0.213, 0.555]) - np.array([-0.255, 0.369, 0.693])) * ease(2.65, 3.35)[:, None]
    release = Rotation.from_rotvec(ease(2.37, 3.14)[:, None] * np.pi * X).as_matrix()
    return palm, release @ reach


def kinematics(t):
    palm, rot = motion(t)
    u, _, _ = schedule(t)
    pitch = 0.398 + 0.137 * np.clip((0.782 - u[:, 2]) / 0.207, 0.0, 1.0) + 0.24 * (u[:, 0] + 0.14)
    left = np.array([-0.715, 0.252, 0.462]) + 0.411 * np.stack([np.sin(pitch), pitch * 0, np.cos(pitch)], 1)
    wr = palm + rot @ WRIST
    along = unit(wr - left)
    dist = np.linalg.norm(wr - left, axis=1, keepdims=True)
    reach = (0.317**2 - 0.288**2 + dist**2) / (2 * dist)
    mix = np.clip(((t - REACH) * FPS - 48) / 48, 0, 1)[:, None]
    mix = mix * mix * (3.0 - 2.0 * mix)
    pole = np.array([-0.71, 0.78, -0.51]) * mix + np.array([0.14, 1.0, 0.04]) * (1.0 - mix)
    elbow = (
        left
        + reach * along
        + np.sqrt(0.317**2 - reach * reach) * unit(pole - along * np.sum(along * pole, 1, keepdims=True))
    )
    bend = rotate_cuff(np.einsum("tji,tj->ti", rot, unit(elbow - wr)))
    # Pronation rotates the actual shell together with the wrist. The left
    # hand frame is mirrored, so change handedness for the rigid arm.
    shell = (rot @ bend)[:, :, [1, 2, 0]]
    shell[:, :, 0] *= -1
    return palm, rot, wr, bend, shell


@wp.kernel
def cloth(
    p: wp.array[wp.vec3],
    old: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    wr: wp.array[wp.vec3],
    arm: wp.array[wp.mat33],
    clock: wp.array[int],
    shear: wp.array[wp.vec3],
    memory: wp.array[wp.vec3],
    palm: wp.array[wp.vec3],
    rot: wp.array[wp.mat33],
    bend: wp.array[wp.mat33],
    ref: wp.array[wp.vec3],
    ns: wp.array[wp.vec3],
    blend: wp.array[float],
):
    j = wp.tid()
    u = p[j]
    v = (u - old[j]) / DT

    wrist_bending(p, f, j, j)
    t = clock[0]
    force = wp.vec3()
    if j < SLEEVE:
        sleeve_bending(p, f, j, j)
        force = sleeve_force(u, v, t, j, wr, arm, shear, memory)
    else:
        off = ref[j] - wp.vec3(-0.087, -0.018, 0.0)
        b = blend[j]
        src = palm[t] + rot[t] * (ref[j] + b * (bend[t] * off - off))
        dst = palm[t + 1] + rot[t + 1] * (ref[j] + b * (bend[t + 1] * off - off))
        inner = rot[t + 1] * wp.normalize(ns[j] + b * (bend[t + 1] * ns[j] - ns[j]))
        force = palm_support(u, v, src, dst, inner, 760.0)
    wp.atomic_add(f, j, force + wp.vec3(0.0, 0.0, -MG * 9.81))
