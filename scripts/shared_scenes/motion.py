# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Plan Cartesian waypoints and play them through the arm servos without writing object states during a rollout."""

import numpy as np
from scene import HOME, KD, KP, H
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation


def route(task, shift, cargo_shift):
    z = task.half[2] + 0.002
    x, y = np.array(task.pickup) + shift
    gx, gy = task.goal
    final = z + (0.046 if task.name == "stack" else 0)
    span = 0.115 if task.name in ("carry", "payload") else 0.050 if task.name in ("handover", "baton") else 0.0
    h = 0.145
    left = np.array([x - span, y, z])
    right = np.array([x + span, y, z])
    lift = np.array([0, 0, h - z])
    park = np.array([0.158, 0.115, 0.218])
    close = 0.009 if task.name in ("handover", "baton") else 0.011
    opened = 0.037 if task.name in ("carry", "payload") else 0.039
    frames = []

    def add(name, duration, a, aperture, b=park, second=opened):
        frames.append((name, duration, np.array([[*a, aperture], [*b, second]])[: task.robots]))

    if task.name in ("drawer", "load"):
        grip = np.array([task.pickup[0] + shift[0], task.pickup[1] + shift[1], 0.052])
        end = np.array([gx, gy, 0.052])
        above = np.array([0.0, 0.0, 0.11])
        item = np.array([0.133, 0.154, 0.025]) + np.r_[cargo_shift, 0.0]
        target = np.array([gx + 0.108, gy, 0.041])
        add("approach", 1.20, grip + above, opened, item + above)
        add("descend", 0.76, grip, opened, item + above)
        add("grasp", 0.50, grip, close, item + above)
        add("pull", 1.28, end, close, item + above)
        add("release", 0.50, end, opened, item + above)
        add("retreat", 0.84, end + above, opened, item + above)
        if task.name == "load":
            wait = np.array([-0.20, -0.142, 0.20])
            add("reach", 0.90, wait, opened, item)
            add("pickup", 0.50, wait, opened, item, close)
            add("raise", 0.80, wait, opened, item + above, close)
            add("transport", 1.24, wait, opened, target + above, close)
            add("lower", 0.88, wait, opened, target, close)
            add("place", 0.50, wait, opened, target)
            add("separate", 0.84, wait, opened, target + above)
            add("settle", 0.32, wait, opened, target + above)
        else:
            add("settle", 0.32, end + above, opened)
        return frames
    if task.name == "push":
        start = np.array([x - 0.05, y, 0.021])
        end = np.array([gx - 0.033, gy, 0.021])
        add("approach", 1.24, start + lift, 0.004)
        add("descend", 0.80, start, 0.004)
        add("push", 1.68, end, 0.004)
        add("backoff", 0.50, end + np.array([-0.028, 0, 0]), 0.004)
        add("retreat", 0.80, end + np.array([-0.028, 0, h]), opened)
        add("settle", 0.32, end + np.array([-0.028, 0, h]), opened)
        return frames
    together = task.name in ("carry", "payload")
    add("approach", 1.0, left + lift, opened, right + lift if together else park)
    add("descend", 0.74, left, opened, right if together else park)
    add("grasp", 0.50, left, close, right if together else park, close if together else opened)
    add("lift", 0.8, left + lift, close, right + lift if together else park, close if together else opened)
    a = np.array([gx - span, gy, h])
    b = np.array([gx + span, gy, h])
    down = np.array([0, 0, final - h])
    if task.name in ("handover", "baton"):
        mid = np.array([-span, 0, h])
        # The supported end sags below the commanded TCP. Align the pad with the groove,
        # measured 2.3 mm low on the central development trajectory.
        receive = np.array([span, 0, h - (0.0023 if task.name == "handover" else 0.0)])
        wait = np.array([-0.150, -0.125, 0.213])
        add("present", 0.78, mid, close, receive + np.array([0, 0, 0.115]))
        add("receive", 0.70, mid, close, receive)
        add("share", 0.48, mid, close, receive, close)
        add("transfer", 0.48, mid, opened, receive, close)
        add("separate", 0.72, mid + np.array([0, 0, 0.115]), opened, receive, close)
        add("transport", 0.78, wait, opened, b, close)
        add("lower", 0.90, wait, opened, b + down, close)
        add("release", 0.48, wait, opened, b + down)
        add("retreat", 0.78, wait, opened, b)
        add("settle", 0.32, wait, opened, b)
    else:
        add("transport", 1.24, a, close, b, close)
        add("lower", 0.84, a + down, close, b + down, close)
        add("release", 0.48, a + down, opened, b + down)
        add("retreat", 0.72, a, opened, b)
        add("settle", 1.50 if task.name == "cylinder" else 0.32, a, opened, b)
    return frames


def start(m, task, shift):
    import mujoco as mj

    d = mj.MjData(m)
    for i in range(task.robots):
        d.qpos[9 * i : 9 * i + 9] = HOME
        d.qpos[9 * i] = -0.37
    if task.name in ("drawer", "load"):
        d.qpos[m.nu + 1 : m.nu + 3] += shift
    else:
        d.qpos[m.nu : m.nu + 2] += shift
    if task.name in ("payload", "push"):
        d.qpos[m.nu + 7 : m.nu + 9] += shift
    mj.mj_forward(m, d)
    return d


def plan(m, task, shift, pace=1.0, cargo_shift=(0.0, 0.0)):
    import mujoco as mj

    d = start(m, task, shift)
    ids = [m.body(f"arm{i}_fr3_fr3_hand_tcp").id for i in range(task.robots)]
    last = np.array([[*d.xpos[j], 0.039] for j in ids])
    rot = [np.diag([1, -1, -1]) if i == 0 else np.diag([-1, 1, -1]) for i in range(len(ids))]
    n = m.nu
    samples = [d.qpos[:n].copy()]
    times = [0]
    phase = []
    J = np.zeros((6, m.nv))
    for label, duration, target in route(task, shift, cargo_shift):
        steps = 4 * round(duration * pace / (4 * H))
        phase.extend([label] * steps)
        for t in range(4, steps + 1, 4):
            u = t / steps
            goal = last + (target - last) * u**3 * (10 + u * (-15 + 6 * u))
            for i, j in enumerate(ids):
                joint = slice(i * 9, i * 9 + 7)
                for _ in range(14):
                    mj.mj_kinematics(m, d)
                    mj.mj_comPos(m, d)
                    err = np.r_[
                        goal[i, :3] - d.xpos[j], Rotation.from_matrix(rot[i] @ d.xmat[j].reshape(3, 3).T).as_rotvec()
                    ]
                    if abs(err).max() < 2e-6:
                        break
                    mj.mj_jac(m, d, J[:3], J[3:], d.xpos[j], j)
                    mat = J[:, joint]
                    d.qpos[joint] += mat.T @ np.linalg.solve(mat @ mat.T + 0.00005 * np.eye(6), err)
                else:
                    raise ValueError((label, i, err))
                d.qpos[9 * i + 7 : 9 * i + 9] = goal[i, 3]
            times.append(len(phase) - steps + t)
            samples.append(d.qpos[:n].copy())
        last = target
    curve = CubicSpline(times, samples, bc_type="clamped")
    ticks = np.arange(len(phase))
    path = curve(ticks)
    ctrl = path + curve(ticks, 1) / H * np.tile(np.divide(KD, KP), task.robots)
    return phase, ctrl


def rollout(m, task, shift, observe, *, error=(0.0, 0.0), pace=1.0):
    import mujoco as mj

    aim = np.add(shift, error)
    if task.name in ("load", "drawer"):
        aim = np.array(error)
    phases, ctrl = plan(m, task, aim, pace, np.add(shift, error))
    d = start(m, task, shift)
    for k, (label, cmd) in enumerate(zip(phases, ctrl, strict=True)):
        d.ctrl[:] = cmd
        # The asset has no drive targets. Add the arm gravity/bias term in joint target space.
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        for i in range(task.robots):
            s = slice(9 * i, 9 * i + 7)
            d.ctrl[s] += d.qfrc_bias[s] / KP[:7]
        warm = d.qacc_warmstart.copy()
        mj.mj_forward(m, d)
        observe(k, label, d, warm)
        if d.warning.number.any() or not np.isfinite(d.qacc).all():
            raise RuntimeError("invalid native trajectory")
        mj.mj_implicit(m, d)
