"""Cache synchronized robot, NeDO and champagne states for the tablecloth preview."""

import argparse
from pathlib import Path

import newton
import numpy as np
import warp as wp
from arm import Arm
from champagne import Champagne
from grip import RADIUS, FingerContact

from newton_neural.examples.nedo_scene import finish, shape_cfg, xform
from newton_neural.nedo import SolverNeDO

OUTPUT = Path("data/banquet/fingers")
NX, NY, DX = 31, 48, 0.015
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
    b.add_shape_capsule(-1, xform=xform(0.164, 0, -0.068), radius=0.118, half_height=0.106, cfg=table)
    for side in (-1, 1):
        b.add_shape_capsule(-1, xform=xform(0.175, 0.116 * side, -0.442), radius=0.093, half_height=0.301, cfg=table)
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
    glass.ke = 4800.0
    wine = b.add_body(xform=xform(0.812, 0.24, 0.005))
    glass.density = 1250.0
    b.add_shape_box(wine, xform=xform(0, 0, 0.004), hx=0.034, hy=0.034, hz=0.004, cfg=glass)
    b.add_shape_capsule(wine, xform=xform(0, 0, 0.056), radius=0.005, half_height=0.048, cfg=glass)
    glass.density = 355.0
    b.add_shape_sphere(wine, xform=xform(0, 0, 0.14), radius=0.042, cfg=glass)
    b.add_cloth_grid(
        pos=wp.vec3(0.635, -NY * DX / 2, 0.002),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=NX,
        dim_y=NY,
        cell_x=DX,
        cell_y=DX,
        mass=0.52 * DX**2,
        particle_radius=RADIUS,
        tri_ke=stiffness,
        tri_ka=stiffness,
        tri_kd=0.0004,
        edge_ke=0.00015,
        edge_kd=0.0004,
    )
    b.particle_mass[:] = [0.52 * DX**2] * len(b.particle_mass)
    return finish(b, soft_ke=1400, soft_mu=mu)


def simulate(args):
    wp.set_device("cuda:0")
    arm = Arm(DT * 2)
    m = build(args.levels, args.mu, args.stiffness)
    pipe = newton.CollisionPipeline(m, soft_contact_gap=0.002, soft_contact_max=6000)
    solver = SolverNeDO(
        m,
        collision_pipeline=pipe,
        iterations=args.iterations,
        particle_enable_self_contact=True,
        particle_self_contact_detector=args.detector,
        particle_self_contact_margin=args.margin,
        particle_self_contact_gap=0.006,
        particle_topological_contact_filter_threshold=1,
        dat_conservative_bound_relaxation=0.7,
    )
    triangles = m.tri_indices.numpy().reshape(-1, 3)
    history = wp.empty(2 * m.particle_count, dtype=wp.vec3) if args.trace else None
    samples = []
    a, b = m.state(), m.state()
    ctrl = m.control()
    hand = FingerContact(
        arm, triangles, DT, args.grip_mu, DX, args.subdivision, args.contact_ke, args.contact_iters, args.thickness / 2
    )
    before = wp.empty_like(a.particle_q)
    transforms = []
    liquid = None
    if not args.dry:
        liquid = Champagne(a.body_q.numpy()[:-8], DT)

    def advance(source, dest, sub):
        source.clear_forces()
        wp.copy(before, source.particle_q)
        if liquid:
            liquid.step(source)
        solver.step(source, dest, ctrl, None, DT)
        hand.step(before, dest, m.particle_mass, sub)
        if history is not None:
            wp.copy(history, dest.particle_q, dest_offset=sub * m.particle_count, count=m.particle_count)

    def pair():
        hand.wrench.zero_()
        hand.stats.zero_()
        advance(a, b, 0)
        advance(b, a, 1)

    pair()
    with wp.ScopedCapture() as capture:
        pair()
    frames = []
    audit = []
    for step in range(round(args.seconds * HZ / 2)):
        t = step * 2 * DT
        forces = hand.wrench.numpy().reshape(-1, 2, 3) * 0.5
        load = forces[:, 0].reshape(2, -1, 3).sum(axis=1)
        now = arm.advance(np.clip((t - LEAD) / args.duration, 0, 1), forces, min(1.0, t / 0.024))
        poses = hand.move(now)
        if args.trace:
            transforms.append(poses)
        wp.capture_launch(capture.graph)
        if history is not None:
            samples.append(history.numpy())
        audit.append(hand.stats.numpy().reshape(2, 2, -1, 5))
        if step % (HZ // 120) == 0:
            cloth = a.particle_q.numpy().reshape(NY + 1, NX + 1, 3)
            cups = a.body_q.numpy()
            water = liquid.x.numpy() if liquid else np.empty((0, 3), "f")
            if not all(np.isfinite(arr).all() for arr in (cloth, cups, water, load)):
                raise ArithmeticError(f"nonfinite state at {t}")
            frames.append((cloth, cups, water, arm.data.qpos.copy(), load, now))
            if len(frames) % 6 == 1:
                print(
                    f"{t:.2f} hand {now[0, 0]:.3f} cloth {cloth[..., 0].min():.3f}..{cloth[..., 0].max():.3f}"
                    f" z {cloth[..., 2].min():.3f}..{cloth[..., 2].max():.3f}"
                    f" grip {audit[-1][1, :, :2, 2]} N {audit[-1][1, :, :2, 0].round(1)} load {load[0, 0]:.2f}"
                    f" top {cups[-9, :3].round(3)} base {cups[0, :3].round(3)}"
                )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    if history is not None:
        np.save(OUTPUT / (args.name + "-hands.npy"), np.concatenate(transforms))
        np.save(OUTPUT / (args.name + "-trace.npy"), np.asarray(samples).reshape(-1, m.particle_count, 3))
    if np.any(np.asarray(audit)[..., 4]):
        raise RuntimeError("contact capacity exceeded")
    np.savez(
        OUTPUT / (args.name + ".npz"),
        **dict(
            zip(["cloth", "cups", "water", "q", "load", "hands"], map(np.stack, zip(*frames, strict=True)), strict=True)
        ),
        duration=args.duration,
        hand_thickness=args.thickness,
        contact_ke=args.contact_ke,
        contact_iters=args.contact_iters,
        subdivision=args.subdivision,
        triangles=triangles,
        self_contact_margin=args.margin,
        contact=np.concatenate(audit),
        grip_mu=args.grip_mu,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--levels", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--seconds", type=float, default=2.45)
    p.add_argument("--duration", type=float, default=0.192)
    p.add_argument("--grip-mu", type=float, default=1.35)
    p.add_argument("--mu", type=float, default=0.05)
    p.add_argument("--stiffness", type=float, default=155.0)
    p.add_argument("--iterations", type=int, default=8)
    p.add_argument("--detector", choices=["bvh", "hash_grid"], default="bvh")
    p.add_argument("--margin", type=float, default=0.005)
    p.add_argument("--subdivision", type=int, default=9)
    p.add_argument("--contact-ke", type=float, default=6.0e8)
    p.add_argument("--contact-iters", type=int, default=155)
    p.add_argument("--thickness", type=float, default=0.003)
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    if not np.isfinite(args.grip_mu) or args.grip_mu < 0:
        p.error("--grip-mu must be finite and nonnegative")
    if not np.isfinite(args.margin) or args.margin <= 0:
        p.error("--margin must be finite and positive")
    if args.subdivision < 1 or args.contact_iters < 1:
        p.error("contact sampling and iteration counts must be positive")
    if not np.isfinite(args.contact_ke) or args.contact_ke <= 0 or not 0 < args.thickness < 0.007:
        p.error("expected positive contact stiffness and a half-thickness below the 3.5 mm query distance")
    if args.duration <= 0 or args.seconds <= 0:
        p.error("duration and seconds must be positive")
    simulate(args)
