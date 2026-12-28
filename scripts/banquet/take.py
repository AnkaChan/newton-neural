"""Cache synchronized robot, NeDO and champagne states for the tablecloth preview."""

import argparse
from pathlib import Path

import newton
import numpy as np
import warp as wp
from arm import START, Arm
from champagne import Champagne

from newton_neural.examples.nedo_scene import finish, shape_cfg, xform
from newton_neural.nedo import SolverNeDO

OUTPUT = Path("data/banquet")
NX, NY, DX = 30, 48, 0.015
HZ = 2160
DT = 1 / HZ
HEIGHT = 0.125
EDGE = 0.67
CENTER = 0.915
LEAD = 0.35


def build(levels, mu, stiffness):
    b = newton.ModelBuilder()
    b.rigid_gap = 0.001
    table = shape_cfg(ke=2.0e4, mu=0.25)
    table.margin = 0.001
    b.add_shape_box(-1, xform=xform(EDGE + 0.46, 0, -0.035), hx=0.46, hy=0.48, hz=0.035, cfg=table)
    b.add_ground_plane(height=-0.84, cfg=table)
    b.add_shape_capsule(-1, xform=xform(0.157, 0, -0.068), radius=0.118, half_height=0.106, cfg=table)
    for side in (-1, 1):
        b.add_shape_capsule(-1, xform=xform(0.168, 0.116 * side, -0.442), radius=0.093, half_height=0.301, cfg=table)
    glass = shape_cfg(ke=2.0e4, mu=mu)
    glass.margin = 0.001
    for level in range(levels):
        n = levels - level
        axis = (np.arange(n) - (n - 1) / 2) * 0.103
        for x in axis:
            for y in axis:
                pos = xform(CENTER + x, y, 0.005 + level * (HEIGHT + 0.0025))
                cup = b.add_body(
                    xform=pos,
                    com=wp.vec3(0.0, 0.0, 0.068),
                    mass=0.165,
                    inertia=wp.mat33(0.00048, 0.0, 0.0, 0.0, 0.00048, 0.0, 0.0, 0.0, 0.00019),
                    lock_inertia=True,
                )
                for z, half, h in [(0.004, 0.035, 0.004), (0.106, 0.049, 0.019)]:
                    b.add_shape_box(cup, xform=xform(0, 0, z), hx=half, hy=half, hz=h, cfg=glass)
                b.add_shape_capsule(cup, xform=xform(0, 0, 0.048), radius=0.005, half_height=0.04, cfg=glass)
    glass.mu = 0.016
    glass.ke = 3200.0
    for x, y, z, hx, hy, hz, mass in [
        (0.902, -0.26, 0.014, 0.056, 0.056, 0.009, 0.46),
        (1.017, -0.26, 0.01, 0.014, 0.078, 0.005, 0.105),
        (1.060, -0.26, 0.01, 0.014, 0.081, 0.005, 0.128),
    ]:
        body = b.add_body(xform=xform(x, y, z))
        glass.density = mass / (8 * hx * hy * hz)
        b.add_shape_box(body, hx=hx, hy=hy, hz=hz, cfg=glass)
    glass.ke = 2.0e4
    glass.density = 840.0
    for x, y, r in [(0.923, 0.251, 0.036), (0.875, 0.312, 0.034), (0.973, 0.194, 0.033)]:
        body = b.add_body(xform=xform(x, y, r + 0.005))
        b.add_shape_sphere(body, radius=r, cfg=glass)
    bottle = b.add_body(xform=xform(1.03, 0.256, 0.005))
    glass.density = 970.0
    b.add_shape_box(bottle, xform=xform(0, 0, 0.101), hx=0.032, hy=0.032, hz=0.101, cfg=glass)
    b.add_shape_capsule(bottle, xform=xform(0, 0, 0.245), radius=0.015, half_height=0.05, cfg=glass)
    wine = b.add_body(xform=xform(0.82, 0.233, 0.005))
    glass.density = 1250.0
    b.add_shape_box(wine, xform=xform(0, 0, 0.004), hx=0.034, hy=0.034, hz=0.004, cfg=glass)
    b.add_shape_capsule(wine, xform=xform(0, 0, 0.056), radius=0.005, half_height=0.048, cfg=glass)
    glass.density = 355.0
    b.add_shape_sphere(wine, xform=xform(0, 0, 0.14), radius=0.042, cfg=glass)
    b.add_cloth_grid(
        pos=wp.vec3(START, -NY * DX / 2, 0.002),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=NX,
        dim_y=NY,
        cell_x=DX,
        cell_y=DX,
        mass=0.52 * DX**2,
        particle_radius=0.00085,
        tri_ke=stiffness,
        tri_ka=stiffness,
        tri_kd=0.0004,
        edge_ke=0.00015,
        edge_kd=0.0004,
    )
    b.particle_mass[:] = [0.52 * DX**2] * len(b.particle_mass)
    return finish(b, soft_ke=800, soft_mu=mu)


@wp.kernel
def handle(
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    anchor: wp.array[wp.vec3],
    reaction: wp.array[wp.vec3],
):
    j = wp.tid()
    side = j // 6
    offset = j % 6
    row = wp.where(side == 0, NY - offset, offset)
    i = row * (NX + 1)
    target = anchor[side] + wp.vec3(0.0, (2.0 * float(side) - 1.0) * float(offset) * DX, 0.0)
    force = 150.0 * (target - x[i]) + 0.115 * (anchor[2 + side] - v[i])
    f[i] = force
    wp.atomic_add(reaction, side, -force)


def simulate(args):
    wp.set_device("cuda:0")
    arm = Arm(DT * 2)
    m = build(args.levels, args.mu, args.stiffness)
    pipe = newton.CollisionPipeline(m, soft_contact_gap=0.002, soft_contact_max=6000)
    solver = SolverNeDO(m, collision_pipeline=pipe, iterations=args.iterations)
    a, b = m.state(), m.state()
    ctrl = m.control()
    anchor = wp.zeros(4, dtype=wp.vec3)
    reaction = wp.zeros(2, dtype=wp.vec3)
    prev = arm.hands()
    anchor.assign(np.vstack([prev, np.zeros_like(prev)]).astype("f"))
    liquid = None
    if not args.dry:
        liquid = Champagne(a.body_q.numpy()[:-8], DT)

    def advance(source, dest):
        source.clear_forces()
        wp.launch(handle, 12, [source.particle_q, source.particle_qd, source.particle_f, anchor, reaction])
        if liquid:
            liquid.step(source)
        solver.step(source, dest, ctrl, None, DT)

    def pair():
        reaction.zero_()
        advance(a, b)
        advance(b, a)

    pair()
    with wp.ScopedCapture() as capture:
        pair()
    frames = []
    for step in range(round(args.seconds * HZ / 2)):
        t = step * 2 * DT
        load = reaction.numpy() * 0.5
        now = arm.advance(np.clip((t - LEAD) / args.duration, 0, 1), load)
        anchor.assign(np.vstack([now, (now - prev) / (2 * DT)]).astype("f"))
        prev = now
        wp.capture_launch(capture.graph)
        if step % (HZ // 120) == 0:
            cloth = a.particle_q.numpy().reshape(NY + 1, NX + 1, 3)
            cups = a.body_q.numpy()
            water = liquid.x.numpy() if liquid else np.empty((0, 3), "f")
            if not all(np.isfinite(arr).all() for arr in (cloth, cups, water, load)):
                raise ArithmeticError(f"nonfinite state at {t}")
            frames.append((cloth, cups, water, arm.data.qpos.copy(), load))
            if len(frames) % 6 == 1:
                print(
                    f"{t:.2f} hand {now[0, 0]:.3f} cloth {cloth[..., 0].min():.3f}..{cloth[..., 0].max():.3f}"
                    f" z {cloth[..., 2].min():.3f}..{cloth[..., 2].max():.3f}"
                    f" load {load[0, 0]:.2f} top {cups[-9, :3].round(3)} base {cups[0, :3].round(3)}"
                )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    np.savez(
        OUTPUT / (args.name + ".npz"),
        **dict(zip(["cloth", "cups", "water", "q", "load"], map(np.stack, zip(*frames, strict=True)), strict=True)),
        duration=args.duration,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--levels", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--seconds", type=float, default=2.45)
    p.add_argument("--duration", type=float, default=0.178)
    p.add_argument("--mu", type=float, default=0.05)
    p.add_argument("--stiffness", type=float, default=155.0)
    p.add_argument("--iterations", type=int, default=8)
    simulate(p.parse_args())
