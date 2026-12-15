# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Grasp and fold a T-shirt on a table with the packaged NeDO deformable optimizer.

Success criteria:
- The grippers spread the crumpled shirt, fold the hem and turn both cuffs inward.
- The folded shirt stays under 30 cm wide and 28 cm deep after release.
- Resting vibration stays below 0.15 mm RMS per video frame. Final drift stays below 5 mm RMS in half a second.
- The shirt stays above the table and the edge lengths stay below 1.5 times their rest lengths.

Runs:
- `python -m newton_neural.examples nedo_cloth_teleop`
- `python -m newton_neural.examples nedo_cloth_teleop --viewer null --test`
- `python -m newton_neural.examples nedo_cloth_teleop --headless --benchmark`
"""

import argparse
import os
import time
from collections import deque
from pathlib import Path

import newton
import numpy as np
import warp as wp

from newton_neural.examples.nedo_scene import CLOTH_DENSITY, finish, shape_cfg
from newton_neural.nedo import SolverNeDO

SIM_HZ = 240
DT = 1 / SIM_HZ
VIDEO_FPS = 60
# The hand path uses 40 keyframe ticks per simulated second, interpolated at every solver step.
TICKS = 40
FRAMES = 24 * SIM_HZ
STILLS = tuple(
    t * SIM_HZ // TICKS
    for t in (
        0,
        60,
        106,
        124,
        160,
        200,
        237,
        278,
        305,
        342,
        360,
        393,
        421,
        462,
        494,
        540,
        569,
        596,
        626,
        667,
        709,
        749,
        775,
        806,
        834,
        878,
        952,
    )
)
CELL = 0.008
# Each joint row contains the free wrist pose (XYZ and XYZW), then the two jaw displacements.
OPEN = 0.033
CLOSED = 0.013
PARK = np.array([[-0.331, 0.096, 0.15], [0.331, 0.096, 0.15]], np.float32)
APPROACH = 44
# Frame, half span, fore-aft position and height in metres.
UNFOLD = (
    (42, 0.13, -0.055, 0.27),
    (76, 0.161, -0.205, 0.45),
    (92, 0.161, -0.195, 0.42),
    (126, 0.16, 0.055, 0.25),
    (163, 0.162, 0.238, 0.033),
)
FOLD = ((218, 0.16, -0.145, 0.135), (248, 0.16, 0.014, 0.195), (280, 0.16, 0.154, 0.108), (298, 0.16, 0.212, 0.04))


def add_gripper(builder):
    """Build a kinematically driven parallel gripper with two prismatic joints."""
    cfg = shape_cfg(ke=60.0, mu=0.85)
    cfg.margin = 0.0003
    cfg.has_shape_collision = False
    palm = builder.add_link(is_kinematic=True)
    builder.add_shape_box(
        palm, xform=wp.transform(wp.vec3(0.0, 0.0, 0.079), wp.quat_identity()), hx=0.045, hy=0.019, hz=0.021, cfg=cfg
    )
    joints = [builder.add_joint_free(palm)]
    for sign in (-1.0, 1.0):
        finger = builder.add_link()
        builder.add_shape_box(
            finger,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.029), wp.quat_identity()),
            hx=0.005,
            hy=0.018,
            hz=0.029,
            cfg=cfg,
        )
        joints.append(
            builder.add_joint_prismatic(
                parent=palm, child=finger, axis=wp.vec3(sign, 0.0, 0.0), limit_lower=CLOSED, limit_upper=OPEN
            )
        )
    builder.add_articulation(joints)


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def shirt():
    """Join front and back at the shoulders, underarms and sides. Leave four openings."""
    points, faces, index = [], [], {}

    def vertex(i, j, side):
        seam = (abs(i) == 20 and j <= 34) or (abs(i) >= 20 and j == 34) or (abs(i) >= 8 and j == 50)
        key = (i, j, 0 if seam else side)
        if key not in index:
            index[key] = len(points)
            x = i * CELL
            sleeve = max(abs(x) - 0.16, 0)
            neck = np.sqrt(max(0.0, 1 - (i / 8) ** 2)) * max(0.0, 1 - (50 - j) / 14)
            y = (j - 25) * CELL - 0.36 * sleeve - 0.043 * neck
            points.append((x, y, 0 if seam else side * 0.003))
        return index[key]

    for side in (-1, 1):
        for j in range(50):
            width = 32 if j >= 34 else 20
            for i in range(-width, width):
                a, b, c, d = [vertex(i + u, j + v, side) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
                flip = (i + j) % 2
                if flip:
                    faces.extend(((a, b, d)[::side], (b, c, d)[::side]))
                else:
                    faces.extend(((a, b, c)[::side], (a, c, d)[::side]))
    return np.array(points, np.float32), np.array(faces, np.int32)


@wp.kernel
def drive(
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    neighbors: wp.array[int],
    starts: wp.array[int],
    hand: wp.array[int],
    offset: wp.array[wp.vec3],
    targets: wp.array[wp.vec3],
    dt: float,
    drag: float,
    velocity: wp.array[wp.vec3],
):
    i = wp.tid()
    h = hand[i]
    if h >= 0:
        target = targets[h] + offset[i]
        target[2] = wp.max(0.0042, target[2])
        delta = target - q[i]
        # A velocity servo capped at 1 m/s leaves position updates to the contact solver.
        step = delta * wp.min(0.65, dt / wp.max(wp.length(delta), 1.0e-7))
        velocity[i] = step / dt
    else:
        # Dampen relative motion along cloth edges. Separate layers in contact can still slide.
        delta_v = wp.vec3(0.0)
        for j in range(starts[i], starts[i + 1]):
            delta_v += qd[neighbors[j]] - qd[i]
        velocity[i] = (qd[i] + 0.55 * delta_v / float(starts[i + 1] - starts[i])) * (1.0 - dt * drag)


class Shirt:
    """Step the garment and both grippers with one captured CUDA graph."""

    def __init__(self, drag=4.0):
        self.rest, self.faces = shirt()
        # Store the one-ring neighbors in contiguous rows for the velocity update.
        edges = np.vstack([self.faces[:, pair] for pair in ([0, 1], [1, 2], [2, 0])])
        src, dst = np.unique(np.vstack((edges, edges[:, ::-1])), axis=0).T
        self.neighbors = wp.array(dst, dtype=int)
        self.starts = wp.array(np.r_[0, np.bincount(src).cumsum()], dtype=int)
        b = newton.ModelBuilder()
        b.add_ground_plane(cfg=shape_cfg(ke=100.0))
        for _ in range(2):
            add_gripper(b)
        b.add_cloth_mesh(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0),
            vertices=self.rest,
            indices=self.faces.flatten().tolist(),
            density=CLOTH_DENSITY,
            tri_ke=40.0,
            tri_ka=72.0,
            tri_kd=0.001,
            edge_ke=0.000015,
            edge_kd=0.0000003,
            particle_radius=0.0017,
        )
        model = finish(b, soft_ke=100.0, soft_mu=0.55)
        model.soft_contact_kd = 0.001
        # Across a seam, opposing layers can be only two rings apart.
        # Keep their contacts and let the detector skip shared vertices.
        self.solver = SolverNeDO(
            model,
            integrate_with_external_rigid_solver=True,
            precision="fp16",
            compile=False,
            iterations=7,
            initialization="inertia-velocity-only",
            friction_epsilon=0.02,
            particle_enable_self_contact=True,
            particle_topological_contact_filter_threshold=0,
            particle_self_contact_detector="spatial_hashing",
            particle_self_contact_margin=0.0032,
            particle_self_contact_gap=0.004,
            collision_pipeline=newton.CollisionPipeline(model, soft_contact_gap=0.012),
        )
        self.state, self.next = model.state(), model.state()
        self.ids = np.full(len(self.rest), -1, np.int32)
        self.offset = np.zeros_like(self.rest)
        self.goals = np.zeros((2, 3), np.float32)
        self.hand = wp.array(self.ids, dtype=int)
        self.local = wp.array(self.offset, dtype=wp.vec3)
        self.targets = wp.array(self.goals, dtype=wp.vec3)
        self.drag = drag
        self.joints = np.zeros((2, 9), np.float32)
        self.joints[:, 6] = 1
        self.grasp = [-1, -1]
        self.patch = [None, None]
        self.age = [0, 0]
        self.departure = np.zeros_like(self.joints)
        self.pick = np.zeros_like(self.goals)
        self.park()
        # Warm up on the actual crumple so that the table contacts are valid.
        self.start = np.load(Path(__file__).with_name("nedo_shirt_start.npy"))
        self.state.particle_q.assign(self.start)
        self.simulate()
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph
        self.reset()

    def park(self):
        """Initialize both the command and the previous pose used for moving contacts."""
        self.joints[:, :3] = PARK
        self.joints[:, 7:] = OPEN
        self.grasp[:] = [-1, -1]
        self.patch[:] = [None, None]
        self.age[:] = [SIM_HZ, SIM_HZ]
        self.next.joint_q.assign(self.joints.ravel())
        newton.eval_fk(self.solver.model, self.next.joint_q, self.next.joint_qd, self.state)

    def simulate(self):
        newton.eval_fk(self.solver.model, self.next.joint_q, self.next.joint_qd, self.next)
        self.solver.step(self.state, self.next, None, None, DT)
        wp.launch(
            drive,
            len(self.rest),
            inputs=[
                self.next.particle_q,
                self.next.particle_qd,
                self.neighbors,
                self.starts,
                self.hand,
                self.local,
                self.targets,
                DT,
                self.drag,
            ],
            outputs=[self.state.particle_qd],
        )
        # Replay advances a single step, so the results must feed the same graph inputs.
        wp.copy(self.state.body_q, self.next.body_q)
        wp.copy(self.state.particle_q, self.next.particle_q)

    def reset(self):
        self.goals.fill(0.0)
        self.ids.fill(-1)
        self.hand.assign(self.ids)
        self.park()
        self.solver.reset(self.state)
        self.state.particle_q.assign(self.start)
        self.state.particle_qd.zero_()
        self.q = self.start.copy()

    def grip(self, h, i):
        """Start an approach to a material point, or open and retract."""
        self.departure[h] = self.joints[h]
        self.age[h] = 0
        self.grasp[h] = -1 if i is None else i
        if i is None:
            self.patch[h] = None
            self.ids[self.ids == h] = -1
            self.hand.assign(self.ids)
        else:
            self.goals[h] = self.q[i]
            near = (np.abs(self.q[:, :2] - self.q[i, :2]) < (0.012, 0.018)).all(axis=1)
            self.goals[h, 2] = self.q[near, 2].max()
            self.pick[h] = self.goals[h]

    def move_grippers(self):
        """Approach, close, carry and withdraw each tool independently."""
        for h, i in enumerate(self.grasp):
            t = self.age[h] * TICKS / SIM_HZ
            self.age[h] += 1
            pose = self.joints[h]
            start = self.departure[h, :3]
            gap = self.departure[h, 7]
            if i < 0:
                if t <= 34:
                    pose[7:] = gap + (OPEN - gap) * ease(t / 6)
                    pose[:3] = start + (PARK[h] - start) * ease((t - 16) / 18)
                    # Clear the garment before traversing. A release high in the air starts by opening.
                    high = max(start[2], PARK[h, 2])
                    pose[2] = start[2] + (high - start[2]) * ease(t / 16) + (PARK[h, 2] - high) * ease((t - 16) / 18)
                continue
            pick = self.pick[h]
            if t < APPROACH:
                pose[:3] = start + (pick - start) * ease(t / 20)
                pose[2] = start[2] + (pick[2] + 0.002 - start[2]) * ease((t - 20) / 16)
                pose[7:] = gap + (OPEN - gap) * ease(t / 6) + (CLOSED - OPEN) * ease((t - 36) / 8)
            elif t > APPROACH:
                # Limit wrist travel to keep the fingertips with the loaded patch as the servo catches up.
                indices = self.patch[h]
                anchor = (self.q[indices] - self.offset[indices]).mean(axis=0)
                target = anchor + np.clip(self.goals[h] - anchor, -0.002, 0.002)
                # Keep the pads above the outer ply when laying down a new fold.
                span = (np.abs(self.q[:, 0] - target[0]) < 0.019) & (np.abs(self.q[:, 1] - target[1]) < 0.019)
                target[2] = max(0.001, self.q[span, 2].max(initial=0.0) - 0.001)
                delta = target - pose[:3]
                pose[:3] += delta * min(1.0, DT / max(np.linalg.norm(delta), 1.0e-6))
                pose[7:] = CLOSED
            else:
                pose[7:] = CLOSED
                # Assist static friction in a small capture volume around the closing pads.
                delta = self.q - pick
                mask = (np.abs(delta) < (0.012, 0.018, 0.020)).all(axis=1) & (self.ids < 0)
                self.patch[h] = np.flatnonzero(mask)
                if not len(self.patch[h]):
                    self.grip(h, None)
                    continue
                self.ids[mask] = h
                self.offset[mask] = delta[mask]
                self.local.assign(self.offset)
                self.hand.assign(self.ids)

    def advance(self):
        self.move_grippers()
        self.next.joint_q.assign(self.joints.ravel())
        self.targets.assign(self.goals)
        wp.capture_launch(self.graph)
        self.q = self.state.particle_q.numpy()

    def release(self):
        for h in range(2):
            if self.grasp[h] >= 0:
                self.grip(h, None)

    def playback(self, k):
        """Pick the shoulders, the hem, then the left and right sides of the folded garment."""
        tick = k * TICKS / SIM_HZ
        for start, duration, points, side in (
            (124, 158, ((-0.16, 0.2), (0.16, 0.2)), 0),
            (360, 110, ((-0.15, -0.19), (0.15, -0.19)), 0),
            (550, 88, ((-0.246, 0.095), (-0.16, -0.18)), -1),
            (718, 88, ((0.16, -0.18), (0.246, 0.095)), 1),
        ):
            t = tick - start
            if t == -APPROACH:
                for h, xy in enumerate(points):
                    self.grip(h, np.linalg.norm(self.rest[:, :2] - xy, axis=1).argmin())
            if t == duration:
                self.release()
            if not 0 <= t < duration:
                continue
            if t == 0:
                self.origin = self.goals.copy()
            if side:
                u = ease(t / duration)
                self.goals[:] = self.origin
                self.goals[:, 0] += (side * 0.093 - self.origin[:, 0]) * (1 - np.cos(np.pi * u))
                self.goals[0 if side < 0 else 1, 1] -= (0.034 if side < 0 else -0.023) * u
                self.goals[:, 2] += (
                    0.78 * np.abs(self.origin[:, 0] - side * 0.093) * np.sin(np.pi * u)
                    + (0.020 if side < 0 else 0.034) * u
                )
            else:
                path, prev = (UNFOLD, 10) if start == 124 else (FOLD, 190)
                local = t + prev
                p0 = self.origin
                for end, x, y, z in path:
                    p1 = np.array([[-x, y, z], [x, y, z]])
                    self.goals[:] = p0 + (p1 - p0) * ease((local - prev) / (end - prev))
                    if local <= end:
                        break
                    prev, p0 = end, p1
            break


def report(sim, render, intervals):
    """Report uncapped rates after GPU completion."""
    elapsed = sum(intervals)
    print(
        f"{len(sim)} frames in {elapsed:.3f} s, {len(sim) / elapsed:.2f} overall FPS, "
        f"{1 / np.mean(sim):.1f} simulation FPS, {len(sim) / SIM_HZ / elapsed:.3f}x real time"
    )
    print(
        f"Mean simulation with readback {np.mean(sim) * 1000:.2f} ms, "
        f"draw and swap {np.mean(render) * 1000:.2f} ms, p99 combined {np.percentile(intervals, 99) * 1000:.2f} ms"
    )
    print(
        f"Slowest {SIM_HZ}-frame window {SIM_HZ / np.convolve(intervals, np.ones(SIM_HZ), 'valid').max():.2f} FPS, "
        f"{np.sum(np.array(intervals) > 1 / 150)} frame intervals over 6.67 ms"
    )


def check_motion(trajectory, shirt):
    """Check clearance, edge extension and spread in physical coordinates."""
    if not np.isfinite(trajectory).all():
        raise ValueError("Nonfinite particle positions")
    edges = shirt.solver.model.edge_indices.numpy()[:, 2:4]
    a, b = edges.T
    rest = np.linalg.norm(shirt.rest[a] - shirt.rest[b], axis=1)
    stretch = np.empty((len(trajectory), len(a)), dtype=np.float32)
    for i in range(0, len(trajectory), SIM_HZ):
        batch = trajectory[i : i + SIM_HZ]
        stretch[i : i + len(batch)] = np.linalg.norm(batch[:, a] - batch[:, b], axis=2) / rest
    lift, spread, hem, left = [t * SIM_HZ // TICKS for t in (200, 310, 500, 670)]
    z = trajectory[:, :, 2]
    print(
        f"Lowest point {z.min() * 1000:.2f} mm, peak edge extension {(stretch.max() - 1) * 100:.1f}%, "
        f"p99 extension {(np.percentile(stretch, 99) - 1) * 100:.2f}%"
    )
    span = np.ptp(trajectory, axis=1)
    print("XYZ spans at reset, spread, hem, left and right folds (m)", span[[0, spread, hem, left, -1]].round(3))
    # A compact pile alone does not demonstrate two successful side folds.
    for sign, frame in ((-1, left), (1, -1)):
        cuff = sign * shirt.rest[:, 0] > 0.236
        x = trajectory[:, cuff, 0]
        if sign * (x[hem].mean() - x[frame].mean()) < 0.10 or abs(x[-1].mean()) > 0.14:
            raise ValueError("A sleeve did not fold inward or the fold reopened")
    # Also check every step so oscillations cannot hide between video samples.
    for settling, hold in enumerate((trajectory[SIM_HZ : 2 * SIM_HZ], trajectory[-SIM_HZ // 2 :])):
        if settling:
            # Folded layers can slide slowly in one direction. Bound this drift separately from jitter.
            drift_mm = 1000 * np.sqrt(np.mean(np.sum((hold[-1] - hold[0]) ** 2, axis=1)))
            print(f"Final half-second drift: {drift_mm:.3f} mm RMS")
            if drift_mm > 5.0:
                raise ValueError("Fold still sliding at the end of playback")
        for hz, limit_mm in ((SIM_HZ, 0.05), (VIDEO_FPS, 0.15)):
            motion = np.diff(hold[:: SIM_HZ // hz], axis=0)
            rms_mm = 1000 * np.sqrt(np.mean(np.sum(motion**2, axis=2)))
            print(f"Resting displacement at {hz} Hz: {rms_mm:.3f} mm RMS")
            if settling and hz == VIDEO_FPS:
                residual = motion - motion.mean(axis=0)
                rms_mm = 1000 * np.sqrt(np.mean(np.sum(residual**2, axis=2)))
                print(f"After removing linear drift: {rms_mm:.3f} mm RMS")
            if rms_mm > limit_mm:
                raise ValueError(f"Resting displacement exceeds {limit_mm} mm RMS at {hz} Hz")
    if (
        z.min() < 0
        or z[lift].min() < 0.025
        or span[0, 1] > 0.28
        or span[spread, 1] < 0.32
        or span[hem, 1] > 0.28
        or span[-1, 1] > 0.28
        or span[-1, 0] > 0.30
        or stretch.max() > 1.5
    ):
        raise ValueError("Check table contact, lift, spread, fold or stretch")


def export_replay(view, args, positions, joint_history, rates):
    """Redraw the measured frames for export so that file I/O never affects the live counter."""
    import pyglet  # noqa: PLC0415 - Only the viewer needs pyglet.

    width, height = view.window.get_framebuffer_size()
    writer = None
    if args.video:
        import imageio_ffmpeg  # noqa: PLC0415 - Only needed for recording.

        writer = imageio_ffmpeg.write_frames(
            str(args.video),
            (width, height),
            fps=VIDEO_FPS,
            pix_fmt_in="rgba",
            quality=8,
            codec="libx264",
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
    try:
        for frame, rate in enumerate(rates):
            save_still = args.evidence and frame in STILLS
            save_video = writer is not None and frame % (SIM_HZ // VIDEO_FPS) == 0
            if save_video or save_still:
                view.window.dispatch_events()
                if view.window.has_exit:
                    break
                view.draw(positions[frame], joint_history[frame], frame, rate)
                pixels = pyglet.image.get_buffer_manager().get_color_buffer().get_image_data()
                if save_video:
                    writer.send(pixels.get_bytes("RGBA", -4 * width))
                if save_still:
                    pixels.save(str(args.evidence / f"frame-{frame:03}.png"))
                view.present()
    finally:
        if writer:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="CUDA device for NeDO.")
    parser.add_argument("--quiet", action="store_true", help="Silence Warp compilation messages.")
    parser.add_argument("--viewer", choices=("gl", "null"), default="gl")
    parser.add_argument("--test", action="store_true", help="Check one full playback and reset.")
    parser.add_argument("--playback", action="store_true", help="Start the built-in two-hand sequence.")
    parser.add_argument("--headless", action="store_true", help="Play once in EGL and exit.")
    parser.add_argument("--benchmark", action="store_true", help="Run one unpaced rendered replay and check motion.")
    parser.add_argument("--video", type=Path, help="Save an MP4 of one replay. Requires imageio-ffmpeg.")
    parser.add_argument("--evidence", type=Path, help="Save selected PNG images and all displayed particle positions.")
    parser.add_argument("--drag", type=float, default=4.0, help="Free velocity damping rate in inverse seconds.")
    args = parser.parse_args()
    if not 0 <= args.drag <= 20:
        parser.error("--drag must be between 0 and 20")
    if args.benchmark and (args.video or args.evidence):
        parser.error("Capture frames in a separate run from the benchmark.")

    wp.config.quiet = args.quiet
    if not wp.is_cuda_available() or not wp.get_device(args.device).is_cuda:
        raise RuntimeError("The spatial hashing detector requires a CUDA device.")
    wp.set_device(args.device)
    shirt = Shirt(args.drag)
    if args.viewer == "null":
        if args.benchmark or args.video or args.headless or args.evidence:
            parser.error("Use --viewer gl for rendered playback.")
        positions = []
        grasp_frames = {tick * SIM_HZ // TICKS for tick in (160, 400, 590, 760)}
        for frame in range(FRAMES):
            shirt.playback(frame)
            shirt.advance()
            positions.append(shirt.q)
            if args.test and frame in grasp_frames:
                # Check both physical finger pairs, not just the rendered joint targets.
                bodies = shirt.state.body_q.numpy().reshape(2, 3, 7)
                np.testing.assert_allclose(bodies[:, 1:, 0] - bodies[:, :1, 0], [[-CLOSED, CLOSED]] * 2, atol=1e-6)
                np.testing.assert_array_equal(np.unique(shirt.ids), [-1, 0, 1])
        if args.test:
            check_motion(np.array(positions), shirt)
            shirt.reset()
            np.testing.assert_array_equal(shirt.joints[:, :3], PARK)
            np.testing.assert_allclose(shirt.joints[:, 7:], OPEN)
            np.testing.assert_array_equal(shirt.ids, -1)
            np.testing.assert_array_equal(shirt.state.particle_q.numpy(), shirt.start)
            np.testing.assert_array_equal(shirt.state.particle_qd.numpy(), 0.0)
        return

    import pyglet  # noqa: PLC0415 - The simulation tests do not require a viewer.

    pyglet.options.headless = args.headless
    if args.headless:
        pyglet.options.headless_device = int(
            os.getenv("EGL_DEVICE_ID", os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")[0] or "0")
        )
    from newton_neural.examples.nedo_shirt_view import HEIGHT, WIDTH, View  # noqa: PLC0415 - Set EGL options first.

    view = View(shirt.rest, shirt.faces, SIM_HZ)
    once = bool(args.test or args.headless or args.benchmark or args.video or args.evidence)
    if once:
        view.frame = 0
    else:
        view.controls(shirt, args.playback)
    print(
        f"{WIDTH}x{HEIGHT}, uncapped, {SIM_HZ} Hz simulation, {len(shirt.q)} particles, "
        f"{len(shirt.faces)} triangles, FP16 network, CUDA graphs, "
        f"{shirt.solver.particle_self_contact_detector}, drag {args.drag:g}/s"
    )
    if args.evidence:
        args.evidence.mkdir(exist_ok=True, parents=True)
    try:
        # Warm the driver, text and shadow passes before measuring.
        view.draw(shirt.q, shirt.joints, 0, None)
        view.present()
        sim, render, positions, intervals = [], [], [], []
        joint_history, rates = [], []
        # Use the same completed frames for both counters. Refresh every 12 steps.
        recent = deque(maxlen=48)
        rate = None
        completed = 0
        previous = time.perf_counter()
        while not view.window.has_exit:
            view.window.dispatch_events()
            if view.window.has_exit:
                break
            frame = view.frame
            if frame is not None:
                shirt.playback(frame)
            start = time.perf_counter()
            shirt.advance()
            stepped = time.perf_counter()
            view.draw(shirt.q, shirt.joints, frame, rate)
            view.present()
            end = time.perf_counter()
            step_time = stepped - start
            interval = end - previous
            previous = end
            if once:
                intervals.append(interval)
                sim.append(step_time)
                render.append(end - stepped)
                positions.append(shirt.q)
                if args.video or args.evidence:
                    joint_history.append(shirt.joints.copy())
                    rates.append(rate)
            recent.append((step_time, interval))
            completed += 1
            if len(recent) == recent.maxlen and completed % 12 == 0:
                rate = tuple(len(recent) / sum(column) for column in zip(*recent, strict=True))
            if frame is not None:
                if frame == FRAMES - 1:
                    if once:
                        break
                    view.frame = None
                else:
                    view.frame += 1
        if once and len(sim) == FRAMES:
            trajectory = np.array(positions)
            if args.evidence:
                np.save(args.evidence / "trajectory.npy", trajectory)
                np.save(args.evidence / "joints.npy", joint_history)
                np.savetxt(
                    args.evidence / "frame-times.csv",
                    np.column_stack((intervals, sim, [pair or (np.nan, np.nan) for pair in rates])),
                    delimiter=",",
                    header="interval_seconds,simulation_seconds,simulation_fps,overall_fps",
                    comments="",
                )
            report(sim, render, intervals)
            check_motion(trajectory, shirt)
            if args.video or args.evidence:
                export_replay(view, args, trajectory, joint_history, rates)
    finally:
        view.window.close()


if __name__ == "__main__":
    main()
