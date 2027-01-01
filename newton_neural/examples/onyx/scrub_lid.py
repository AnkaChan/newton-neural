# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""NeDO hinged seat and cover lifted by the left glove."""

import argparse
from pathlib import Path

import newton
import numpy as np
import warp as wp
from demo_clock import FPS, FrameStepper
from scrub import DT, END, HZ, MG, NG, SKIN, SLEEVE, WARM, glove_net, membrane, tick
from scrub_sleeve import PIVOT, STOP, cloth, kinematics
from wash_glove import WRIST, glove, normals, triangles

from newton_neural.examples.nedo_scene import finish, xform
from newton_neural.nedo import SolverNeDO


@wp.kernel
def hinge(
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    torque: wp.array[wp.vec3],
):
    r = wp.transform_get_rotation(q[1])
    delta = r * wp.quat_inverse(wp.transform_get_rotation(old[1]))
    omega = 2.0 * wp.sign(delta[3]) * delta[1] / DT
    tangent = wp.quat_rotate(r, wp.vec3(0.0, 0.0, 1.0))
    along = wp.quat_rotate(r, wp.vec3(-1.0, 0.0, 0.0))
    theta = wp.atan2(tangent[0], tangent[2])
    moment = 1.38 * 9.81 * (0.192 * along[0] + 0.016 * tangent[0]) - 0.39 * omega
    if theta < 0.0:
        moment += wp.max(0.0, -1800.0 * theta - 17.0 * omega)
    if theta > STOP:
        moment -= wp.max(0.0, 1800.0 * (theta - STOP) + 17.0 * omega)
    wp.atomic_add(torque, 1, wp.vec3(0.0, moment, 0.0))


@wp.func
def ellipse(dx: float, y: float, rx: float, ry: float):
    r = wp.length(wp.vec2(dx / rx, y / ry))
    grad = wp.vec3(-dx / (rx * rx), y / (ry * ry), 0.0)
    n = wp.normalize(grad)
    return wp.vec4(n[0], n[1], 0.0, (r - 1.0) * ry)


@wp.func
def slab(a: wp.vec4, h: float, lo: float, hi: float):
    if lo - h > a[3] and lo - h > h - hi:
        return wp.vec4(0.0, 0.0, -1.0, lo - h)
    if h - hi > a[3]:
        return wp.vec4(0.0, 0.0, 1.0, h - hi)
    return a


@wp.func
def seat_surface(local: wp.vec3):
    # Normal and signed gap to the annulus, solid cover and rubber feet.
    x = -local[0]
    y = local[1]
    h = local[2]
    outer = ellipse(x - 0.19, y, 0.212, 0.185)
    inner = -ellipse(x - 0.19, y, 0.135, 0.112)
    if inner[3] > outer[3]:
        outer = inner
    result = slab(outer, h, -0.013, 0.012)
    top = slab(ellipse(x - 0.194, y, 0.215, 0.187), h, 0.019, 0.042)
    if top[3] < result[3]:
        result = top
    for i in range(2):
        for j in range(2):
            foot = slab(
                ellipse(
                    x - 0.083 - 0.223 * float(i),
                    y + 0.109 - 0.218 * float(j),
                    0.012,
                    0.012,
                ),
                h,
                -0.042,
                -0.012,
            )
            if foot[3] < result[3]:
                result = foot
    return result


@wp.kernel
def seat_contact(
    p: wp.array[wp.vec3],
    prev: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
    load: wp.array[float],
    gain: float,
):
    j = wp.tid()
    u = p[j]
    # The kneeling leg stays fixed. Include the knee shell and its axle
    # when the robot withdraws the hand after the lift.
    knee = u - wp.vec3(-0.343, 0.213, 0.447)
    axle = wp.vec3(knee[0], knee[1] - wp.clamp(knee[1], -0.045, 0.045), knee[2])
    gap_knee = wp.length(knee) - 0.067
    knee_n = wp.normalize(knee)
    if wp.length(axle) - 0.0485 < gap_knee:
        gap_knee = wp.length(axle) - 0.0485
        knee_n = wp.normalize(axle)
    if gap_knee < 0.0015:
        reaction = wp.max(0.0, 1700.0 * (0.0015 - gap_knee) - 0.16 * wp.dot(u - prev[j], knee_n) / DT)
        wp.atomic_add(f, j, reaction * knee_n)
    # Stationary porcelain rim, top at z=0.418 m.
    outer = ellipse(-u[0], u[1], 0.215, 0.178)
    inner = -ellipse(-u[0], u[1], 0.159, 0.134)
    if inner[3] > outer[3]:
        outer = inner
    rim = slab(outer, u[2], 0.385, 0.418)
    if rim[3] < 0.0015:
        out = wp.vec3(rim[0], rim[1], rim[2])
        pressure_rim = wp.max(0.0, 1700.0 * (0.0015 - rim[3]) - 0.16 * wp.dot(u - prev[j], out) / DT)
        wp.atomic_add(f, j, pressure_rim * out)
    local = wp.transform_point(wp.transform_inverse(q[1]), u)
    surf = seat_surface(local)
    depth = 0.0014 - surf[3]
    load[j] = 0.0
    if depth > 0.0 and gain > 0.0:
        n = wp.transform_vector(q[1], wp.vec3(surf[0], surf[1], surf[2]))
        dv = (wp.transform_point(old[1], local) - prev[j]) / DT
        vn = wp.dot(dv, n)
        vt = dv - vn * n
        pressure = wp.max(0.0, 1800.0 * depth - 0.16 * vn)
        contact = pressure * (n - 0.18 * vt / (wp.length(vt) + 0.01))
        load[j] = pressure
        wp.atomic_add(f, j, contact)
        wp.atomic_add(force, 1, -contact)
        wp.atomic_add(torque, 1, -wp.cross(u - wp.transform_get_translation(q[1]), contact))


class Lid(SolverNeDO):
    def _evaluate_forces(self, state_in, state_out, control, contacts, dt):
        super()._evaluate_forces(state_in, state_out, control, contacts, dt)
        base = [state_in.particle_q, self.particle_q_prev, self.particle_forces]
        rigid = [state_in.body_q, self.body_q_prev]
        wp.launch(hinge, 1, [*rigid, self.body_torques])
        wp.launch(cloth, NG, base + self.hand)
        wp.launch(
            membrane,
            len(self.stiff),
            [base[0], base[1], self.rest, self.links, self.stiff, base[2], 0],
        )
        wp.launch(
            seat_contact,
            NG,
            base + rigid + [self.body_forces, self.body_torques, self.load, self.gain],
        )


def simulate(path, seconds, gain):
    lead = round(WARM * HZ)
    frames = round(seconds * FPS)
    t = (np.arange(lead + frames * (HZ // FPS) + 2) - lead) / HZ
    palm, rot, wr, bend, arm = kinematics(t)
    ref, faces, region, weights = glove(curl=0.13)
    v = ref - WRIST
    initial = palm[0] + (ref + weights[:, None] * (v @ bend[0].T - v)) @ rot[0].T
    model = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    base = model.add_link(is_kinematic=True)
    link = model.add_link(
        xform=xform(*PIVOT),
        mass=1.38,
        inertia=wp.mat33(*np.diag([0.016, 0.074, 0.086]).ravel()),
        lock_inertia=True,
    )
    model.add_articulation(
        [
            model.add_joint_fixed(-1, base),
            model.add_joint_revolute(base, link, axis=newton.Axis.Y, parent_xform=xform(*PIVOT)),
        ]
    )

    for point in initial:
        model.add_particle(pos=wp.vec3(*point), vel=wp.vec3(), mass=MG, radius=0.002)
    m = finish(model)
    sim = Lid(m, iterations=36, precision="fp32", compile=False, initialization="inertia-full")
    sim.time = wp.zeros(1, dtype=int)
    sim.load = wp.zeros(NG, dtype=float)
    sim.gain = gain
    sim.slip = wp.zeros(SLEEVE, dtype=wp.vec3)
    sim.memory = wp.zeros_like(sim.slip)
    sim.rest = wp.array(SKIN.astype("f"), dtype=wp.vec3)
    glove_net(sim)
    sim.hand = [
        wp.array(wr.astype("f"), dtype=wp.vec3),
        wp.array(arm.astype("f"), dtype=wp.mat33),
        sim.time,
        sim.slip,
        sim.memory,
        wp.array(palm.astype("f"), dtype=wp.vec3),
        wp.array(rot.astype("f"), dtype=wp.mat33),
        wp.array(bend.astype("f"), dtype=wp.mat33),
        wp.array(ref.astype("f"), dtype=wp.vec3),
        wp.array(normals(ref, faces).astype("f"), dtype=wp.vec3),
        wp.array(weights.astype("f")),
    ]
    a, b = m.state(), m.state()
    ctrl = m.control()

    def step(src, dst):
        sim.step(src, dst, ctrl, None, DT)
        wp.copy(sim.slip, sim.memory)
        wp.launch(tick, 1, [sim.time])

    clock = FrameStepper(step, a, b, HZ)
    clock.advance_steps(lead)
    skin = np.empty((frames + 1, NG, 3), "f")
    body = np.empty((frames + 1, 7), "f")
    load = np.empty((frames + 1, NG), "f")
    for i in range(frames + 1):
        if i:
            clock.advance()
        skin[i] = a.particle_q.numpy()
        body[i] = a.body_q.numpy()[1]
        load[i] = sim.load.numpy()
        assert np.isfinite(skin[i]).all() and abs(skin[i]).max() < 2
        if not i % 15:
            print(i, np.round(body[i], 5), load[i].sum(), flush=True)
    idx = slice(lead, None, HZ // FPS)
    np.savez(
        path,
        pos=skin,
        n=0,
        first=NG,
        skin_tri=triangles(faces),
        region=region,
        arm=arm[idx],
        wrist=wr[idx],
        palm=palm[idx],
        rot=rot[idx],
        hz=HZ,
        body=body,
        angle=2 * np.arctan2(body[:, 4], body[:, 6]),
        contact=load,
        force=load.sum(1),
        gain=gain,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--no-contact", action="store_true")
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args()
    wp.set_device("cuda:0")
    simulate(
        args.path,
        args.seconds or (4 if args.no_contact else END),
        0.0 if args.no_contact else 1.0,
    )
