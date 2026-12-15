# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Grasp and fold a T-shirt on a table with the packaged NeDO deformable optimizer.

Use --mesh 10000 --playback for the finer shirt, or --mesh 10000 --headless
--video shirt.mp4 to export it with imageio-ffmpeg. This experimental mesh can
exceed the stretch and alignment limits of the default replay.

Success criteria:
- The grippers spread the crumpled shirt, turn both cuffs inward and fold the hem.
- The folded shirt stays under 30 cm wide and 28 cm deep. Both shoulders stay within 2 cm of the hem along the table.
- The shoulders stay below 65 mm on average after the last grasp. The folded stack settles below 90 mm.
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

from newton_neural.examples.nedo_panda import add_gripper
from newton_neural.examples.nedo_scene import CLOTH_DENSITY, finish, shape_cfg
from newton_neural.nedo import SolverNeDO

SIM_HZ = 240
DT = 1 / SIM_HZ
VIDEO_FPS = 60
# The hand path uses 40 keyframe ticks per simulated second, interpolated at every solver step.
TICKS = 40
FRAMES = 27 * SIM_HZ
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
        904,
        1072,
    )
)
CELL = 0.008
# Each joint row contains the free wrist pose (XYZ and XYZW), then the two jaw displacements.
OPEN = 0.023
RELEASE = 0.020
CLOSED = 0.0005
PARK = np.array([[-0.331, 0.096, 0.15], [0.331, 0.096, 0.15]], np.float32)
APPROACH = 44
# Frame, half span, fore-aft position and height in metres.
UNFOLD = (
    (42, 0.13, -0.055, 0.27),
    (76, 0.161, -0.205, 0.45),
    (92, 0.161, -0.195, 0.42),
    (126, 0.16, 0.055, 0.25),
    (163, 0.162, 0.241, 0.031),
)
HALF_SPAN = 0.049
FOLD = (
    (218, HALF_SPAN, 0.259, 0.127),
    (248, HALF_SPAN, 0.158, 0.158),
    (280, HALF_SPAN, 0.026, 0.10),
    (298, HALF_SPAN, -0.023, 0.056),
)
# The finer mesh uses a lower shoulder arc and a stationary release.
FINE_FOLD = (
    (218, HALF_SPAN, 0.245, 0.116),
    (248, HALF_SPAN, 0.158, 0.144),
    (280, HALF_SPAN, 0.026, 0.10),
    (298, HALF_SPAN, -0.056, 0.045),
)
OPEN_TICKS = 6
LIFT_TICK = 10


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
def damp(
    qd: wp.array[wp.vec3],
    neighbors: wp.array[int],
    starts: wp.array[int],
    dt: float,
    drag: float,
    smoothing: float,
    velocity: wp.array[wp.vec3],
):
    i = wp.tid()
    delta_v = wp.vec3(0.0)
    for j in range(starts[i], starts[i + 1]):
        delta_v += qd[neighbors[j]] - qd[i]
    velocity[i] = (qd[i] + smoothing * delta_v / float(starts[i + 1] - starts[i])) * (1.0 - dt * drag)


class Shirt:
    """Step the garment and both grippers with one captured CUDA graph."""

    def __init__(self, drag=1.0, mu=2.6, *, mesh=4854, iterations=7):
        self.fine = mesh == 10000
        self.smoothing = 0.22 if self.fine else 0.33
        self.fold_path = FINE_FOLD if self.fine else FOLD
        if self.fine:
            with np.load(Path(__file__).with_name("nedo_shirt_10k.npz")) as garment:
                self.rest = garment["rest"]
                self.faces = garment["faces"]
                self.start = garment["start"]
        else:
            self.rest, self.faces = shirt()
            self.start = np.load(Path(__file__).with_name("nedo_shirt_start.npy"))
        # Store the one-ring neighbors in contiguous rows for the velocity update.
        edges = np.vstack([self.faces[:, pair] for pair in ([0, 1], [1, 2], [2, 0])])
        src, dst = np.unique(np.vstack((edges, edges[:, ::-1])), axis=0).T
        self.neighbors = wp.array(dst, dtype=int)
        self.starts = wp.array(np.r_[0, np.bincount(src).cumsum()], dtype=int)
        b = newton.ModelBuilder()
        b.add_ground_plane(cfg=shape_cfg(ke=185.0, mu=0.60))
        for _ in range(2):
            add_gripper(b, mu)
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
            tri_kd=0.0004,
            edge_ke=0.000004,
            edge_kd=0.00000008,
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
            iterations=iterations,
            initialization="inertia-velocity-only",
            friction_epsilon=0.009,
            particle_fp64_reductions=True,
            particle_enable_self_contact=True,
            particle_vertex_contact_buffer_size=96,
            particle_edge_contact_buffer_size=256,
            particle_topological_contact_filter_threshold=0,
            particle_self_contact_detector="spatial_hashing",
            particle_self_contact_margin=0.00225 if mesh == 10000 else 0.0032,
            particle_self_contact_gap=0.004,
            collision_pipeline=newton.CollisionPipeline(model, soft_contact_max=8192, soft_contact_gap=0.009),
        )
        self.state, self.next = model.state(), model.state()
        self.goals = np.zeros((2, 3), np.float32)
        self.drag = drag
        self.joints = np.zeros((2, 9), np.float32)
        self.joints[:, 6] = 1
        self.closing = [False, False]
        self.at_hem = [False, False]
        self.age = [0, 0]
        self.yaw = np.zeros(2)
        self.departure = np.zeros_like(self.joints)
        self.pick = np.zeros_like(self.goals)
        self.park()
        # Warm up on the actual crumple so that the table contacts are valid.
        self.state.particle_q.assign(self.start)
        self.simulate()
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph
        self.reset()

    def park(self):
        """Initialize both the command and the previous pose used for moving contacts."""
        self.joints[:, 5:7] = [0.0, 1.0]
        self.pressing = False
        self.yaw.fill(0.0)
        self.joints[:, :3] = PARK
        self.joints[:, 7:] = OPEN
        self.closing[:] = [False, False]
        self.at_hem[:] = [False, False]
        self.age[:] = [SIM_HZ, SIM_HZ]
        self.next.joint_q.assign(self.joints.ravel())
        newton.eval_fk(self.solver.model, self.next.joint_q, self.next.joint_qd, self.state)

    def simulate(self):
        newton.eval_fk(self.solver.model, self.next.joint_q, self.next.joint_qd, self.next)
        self.solver.step(self.state, self.next, None, None, DT)
        wp.launch(
            damp,
            len(self.rest),
            inputs=[self.next.particle_qd, self.neighbors, self.starts, DT, self.drag, self.smoothing],
            outputs=[self.state.particle_qd],
        )
        # Replay advances a single step, so the results must feed the same graph inputs.
        wp.copy(self.state.body_q, self.next.body_q)
        wp.copy(self.state.particle_q, self.next.particle_q)

    def reset(self):
        self.goals.fill(0.0)
        self.park()
        self.solver.reset(self.state)
        self.state.particle_q.assign(self.start)
        self.state.particle_qd.zero_()
        self.q = self.start.copy()

    def grip(self, h, point, half_yaw=0.0, *, at_hem=False):
        """Command a wrist target and let contact determine which layers move."""
        self.departure[h] = self.joints[h]
        self.age[h] = 0
        self.yaw[h] = half_yaw
        self.closing[h] = point is not None
        self.at_hem[h] = at_hem
        if point is not None:
            self.goals[h] = point
            self.pick[h] = point

    def surface_pick(self, i):
        """Reach into a wrinkle, leaving room above the table."""
        point = self.q[i].copy()
        near = (np.abs(self.q[:, :2] - point[:2]) < (0.009, 0.009)).all(axis=1)
        point[2] = max(0.006, self.q[near, 2].max() - 0.020)
        return point

    def move_grippers(self):
        """Approach, close, carry and withdraw each tool independently."""
        if self.pressing:
            return
        for h, closing in enumerate(self.closing):
            t = self.age[h] * TICKS / SIM_HZ
            self.age[h] += 1
            pose = self.joints[h]
            start = self.departure[h, :3]
            gap = self.departure[h, 7]
            yaw0 = np.arctan2(self.departure[h, 5], self.departure[h, 6])
            angle = yaw0 + (self.yaw[h] - yaw0) * ease((t - 24) / 10 if not closing else t / 10)
            pose[5:7] = [np.sin(angle), np.cos(angle)]
            if not closing:
                if t <= 34:
                    if self.fine:
                        # Keep the wrist fixed until the pads open fully and the fabric has time to slip free.
                        pose[7:] = gap + (OPEN - gap) * ease(t / OPEN_TICKS)
                        delay, clear = LIFT_TICK, 21
                    else:
                        # The coarse replay slides the rear finger off the collar before rising.
                        opening = 0.012 if self.at_hem[h] else RELEASE
                        delay, clear = (4 if self.at_hem[h] else 0), 16
                        pose[7:] = gap + (opening - gap) * ease(t / 4) + (OPEN - opening) * ease((t - 16) / 14)
                    # Rise vertically before returning to park.
                    travel = ease((t - clear) / (34 - clear))
                    pose[:3] = start + (PARK[h] - start) * travel
                    if self.at_hem[h] and not self.fine:
                        pose[1] -= 0.058 * ease(t / 9) * ease((33 - t) / 15)
                    high = max(start[2], PARK[h, 2])
                    pose[2] = (
                        start[2]
                        + (high - start[2]) * ease((t - delay) / (clear - delay))
                        + (PARK[h, 2] - high) * travel
                    )
                continue
            pick = self.pick[h]
            if t < APPROACH:
                pose[:3] = start + (pick - start) * ease(t / 20)
                pose[2] = start[2] + (pick[2] - start[2]) * ease((t - 18) / 15)
                pose[7:] = gap + (OPEN - gap) * ease(t / 6) + (CLOSED - OPEN) * ease((t - 32) / 12)
            else:
                delta = self.goals[h] - pose[:3]
                pose[:3] += delta * min(1.0, DT * 0.72 / max(np.linalg.norm(delta), 1.0e-6))
                pose[7:] = CLOSED

    def advance(self):
        self.move_grippers()
        self.next.joint_q.assign(self.joints.ravel())
        wp.capture_launch(self.graph)
        self.q = self.state.particle_q.numpy()

    def release(self, *, at_hem=False):
        if self.pressing:
            self.pressing = False
            for h in range(2):
                self.grip(h, None)
            return
        for h in range(2):
            if self.closing[h]:
                self.grip(h, None, at_hem=at_hem)

    def smooth(self, t):
        """Press the stack with open fingers, spread them and lift away."""
        self.pressing = t < 110
        move = ease(t / 18) - ease((t - 92) / 18)
        press = ease((t - 18) / 20) - ease((t - 72) / 20)
        pull = ease((t - 36) / 36)
        yaw = move * np.pi / 4
        spread = 0.005 if self.fine else 0.007
        stroke = (0.008, 0.018) if self.fine else (0.010, 0.026)
        for h, pose in enumerate(self.joints):
            pose[5:7] = [np.sin(yaw), np.cos(yaw)]
            x = 0.024 + (2 * h - 1) * (HALF_SPAN + spread * pull)
            # The right shoulder lands farther from the hem. Give it a longer stroke.
            y = 0.044 - stroke[h] * pull
            pose[0] = PARK[h, 0] + (x - PARK[h, 0]) * move
            pose[1] = PARK[h, 1] + (y - PARK[h, 1]) * move
            pose[2] = PARK[h, 2] + (0.040 - PARK[h, 2]) * press
            pose[7:] = OPEN + (0.012 + 0.002 * pull - OPEN) * move

    def playback(self, k):
        """Spread the shirt, fold each side inward and fold the shoulders toward the hem."""
        tick = k * TICKS / SIM_HZ
        if 840 <= tick <= 950:
            self.smooth(tick - 840)
            return
        for start, duration, side in ((124, 158, 0), (360, 88, -1), (528, 88, 1), (696, 110, 0)):
            t = tick - start
            if t == -APPROACH:
                # The initial shoulder and sleeve targets are calibrated for this crumple.
                if start == 124:
                    self.grip(0, [-0.130, -0.163, 0.028])
                    self.grip(1, [0.142, -0.155, 0.005])
                elif side:
                    sleeve = int(side > 0)
                    self.grip(sleeve, [-0.181, 0.203, 0.026] if side < 0 else [0.206, 0.194, 0.012])
                    corner = np.linalg.norm(self.rest[:, :2] - (side * 0.16, -0.20), axis=1).argmin()
                    self.grip(1 - sleeve, self.surface_pick(corner))
                else:
                    # Rotate both hands 90 degrees to grasp across the shoulders.
                    for h, x in enumerate((-HALF_SPAN, HALF_SPAN)):
                        i = np.argmin(-self.q[:, 1] + 1.8 * abs(self.q[:, 0] - x))
                        inset = 0.005 if h == 0 else 0.009
                        self.grip(h, [x, self.q[i, 1] - inset, 0.005], np.pi / 4)
            if t == duration:
                self.release(at_hem=start == 696)
            if not 0 <= t < duration:
                continue
            if t == 0:
                self.origin = self.goals.copy()
            if side:
                u = ease(t / duration)
                self.goals[:] = self.origin
                if self.fine:
                    goal = np.array([0.047, 0.009]) if side < 0 else np.array([0.006, -0.030])
                    pull, height = (0.021, 0.022) if side < 0 else (0.032, 0.030)
                else:
                    goal = np.array([0.064, 0.020]) if side < 0 else np.array([-0.005, -0.042])
                    pull, height = (0.028, 0.020) if side < 0 else (0.044, 0.028)
                self.goals[:, 0] += (goal - self.origin[:, 0]) * (1 - np.cos(np.pi * u)) * 0.5
                self.goals[0 if side < 0 else 1, 1] -= pull * u
                self.goals[:, 2] += (
                    0.38 * np.abs(self.origin[:, 0] - goal) * np.sin(np.pi * u) + (height - self.origin[:, 2]) * u
                )
            else:
                path, prev = (UNFOLD, 10) if start == 124 else (self.fold_path, 190)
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


class MotionError(ValueError):
    """The replay missed a physical target for a grasp, fold or settling phase."""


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
    lift, spread, left, right = [t * SIM_HZ // TICKS for t in (200, 315, 483, 651)]
    z = trajectory[:, :, 2]
    print(
        f"Lowest point {z.min() * 1000:.2f} mm, peak edge extension {(stretch.max() - 1) * 100:.1f}%, "
        f"p99 extension {(np.percentile(stretch, 99) - 1) * 100:.2f}%"
    )
    span = np.ptp(trajectory, axis=1)
    print("XYZ spans at reset, spread, left, right and cross folds (m)", span[[0, spread, left, right, -1]].round(3))
    # A compact pile alone does not demonstrate two successful side folds.
    for sign, frame in ((-1, left), (1, right)):
        cuff = sign * shirt.rest[:, 0] > 0.236
        x = trajectory[:, cuff, 0]
        if sign * (x[spread].mean() - x[frame].mean()) < 0.10 or abs(x[-1].mean()) > 0.14:
            raise MotionError("A sleeve did not fold inward or the fold reopened")
    # Measure each half separately so a skewed fold cannot pass by averaging the two sides.
    shoulder = (shirt.rest[:, 1] > 0.19) & (np.abs(shirt.rest[:, 0]) <= 0.16)
    hem = shirt.rest[:, 1] < -0.199
    # A shoulder can reach the hem and then ride up with a withdrawing finger.
    released = trajectory[806 * SIM_HZ // TICKS :]
    peak_shoulder = released[:, shoulder, 2].mean(axis=1).max()
    settled = trajectory[-2 * SIM_HZ :]
    peak_stack = settled[:, :, 2].max()
    print(f"Peak mean shoulder height {peak_shoulder * 1000:.1f} mm, settled peak {peak_stack * 1000:.1f} mm")
    if peak_shoulder > 0.065 or peak_stack > 0.090:
        raise MotionError("The top layer curled up after release")
    for side in (-1, 1):
        half = side * shirt.rest[:, 0] > 0
        gap = settled[:, shoulder & half, 1].mean(axis=1) - settled[:, hem & half, 1].mean(axis=1)
        print(
            f"Shoulder to hem offset on side {side:+d} over final two seconds: "
            f"{gap.min() * 1000:.1f} to {gap.max() * 1000:.1f} mm"
        )
        if np.abs(gap).max() > 0.020:
            raise MotionError("Shoulders and hem did not line up after release")
    # Also check every step so oscillations cannot hide between video samples.
    for settling, hold in enumerate((trajectory[SIM_HZ : 2 * SIM_HZ], trajectory[-SIM_HZ // 2 :])):
        if settling:
            # Folded layers can slide slowly in one direction. Bound this drift separately from jitter.
            drift_mm = 1000 * np.sqrt(np.mean(np.sum((hold[-1] - hold[0]) ** 2, axis=1)))
            print(f"Final half-second drift: {drift_mm:.3f} mm RMS")
            if drift_mm > 5.0:
                raise MotionError("Fold still sliding at the end of playback")
        for hz, limit_mm in ((SIM_HZ, 0.05), (VIDEO_FPS, 0.15)):
            motion = np.diff(hold[:: SIM_HZ // hz], axis=0)
            rms_mm = 1000 * np.sqrt(np.mean(np.sum(motion**2, axis=2)))
            print(f"Resting displacement at {hz} Hz: {rms_mm:.3f} mm RMS")
            if settling and hz == VIDEO_FPS:
                residual = motion - motion.mean(axis=0)
                rms_mm = 1000 * np.sqrt(np.mean(np.sum(residual**2, axis=2)))
                print(f"After removing linear drift: {rms_mm:.3f} mm RMS")
            if rms_mm > limit_mm:
                raise MotionError(f"Resting displacement exceeds {limit_mm} mm RMS at {hz} Hz")
    if (
        z.min() < 0
        or z[lift].min() < 0.025
        or span[0, 1] > 0.28
        or span[spread, 1] < 0.32
        or (trajectory[right, shirt.rest[:, 1] > 0.18, 1] - trajectory[-1, shirt.rest[:, 1] > 0.18, 1]).mean() < 0.10
        or span[-1, 1] > 0.28
        or span[-1, 0] > 0.30
        or stretch.max() > 1.5
    ):
        raise MotionError("Check table contact, lift, spread, fold or stretch")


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
        stride = SIM_HZ // VIDEO_FPS
        # The 10k recording samples the last step of each video interval.
        sample = stride - 1 if args.mesh == 10000 else 0
        for frame, rate in enumerate(rates):
            save_still = args.evidence and frame in STILLS
            save_video = writer is not None and frame % stride == sample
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
    parser.add_argument("--drag", type=float, default=1.0, help="Free velocity damping rate in inverse seconds.")
    parser.add_argument("--mesh", type=int, choices=(4854, 10000), default=4854, help="Shirt vertex count.")
    parser.add_argument(
        "--iterations", type=int, choices=(5, 7), default=7, help="NeDO iterations per simulation step."
    )
    args = parser.parse_args()
    if not 0 <= args.drag <= 20:
        parser.error("--drag must be between 0 and 20")
    if args.benchmark and (args.video or args.evidence):
        parser.error("Capture frames in a separate run from the benchmark.")

    wp.config.quiet = args.quiet
    if not wp.is_cuda_available() or not wp.get_device(args.device).is_cuda:
        raise RuntimeError("The spatial hashing detector requires a CUDA device.")
    wp.set_device(args.device)
    shirt = Shirt(args.drag, mesh=args.mesh, iterations=args.iterations)
    if args.viewer == "null":
        if args.benchmark or args.video or args.headless or args.evidence:
            parser.error("Use --viewer gl for rendered playback.")
        positions = []
        grasp_frames = {tick * SIM_HZ // TICKS for tick in (160, 400, 590, 760, 790)}
        for frame in range(FRAMES):
            shirt.playback(frame)
            shirt.advance()
            positions.append(shirt.q)
            if args.test and shirt.fine and not shirt.pressing:
                for h, closing in enumerate(shirt.closing):
                    if closing:
                        continue
                    elapsed = (shirt.age[h] - 1) * TICKS / SIM_HZ
                    if elapsed <= LIFT_TICK:
                        np.testing.assert_allclose(shirt.joints[h, :7], shirt.departure[h, :7], atol=1e-7)
                    if OPEN_TICKS <= elapsed <= 34:
                        np.testing.assert_allclose(shirt.joints[h, 7:], OPEN, atol=1e-7)
            if args.test and frame in grasp_frames:
                # Check both physical finger pairs, not just the rendered joint targets.
                bodies = shirt.state.body_q.numpy().reshape(2, 3, 7)
                axis = int(frame >= 696 * SIM_HZ // TICKS)
                np.testing.assert_allclose(
                    bodies[:, 1:, axis] - bodies[:, :1, axis], [[CLOSED, -CLOSED]] * 2, atol=1e-6
                )
                # A closed jaw can be empty. Check for fabric in the pad region of each hand.
                for wrist in shirt.joints:
                    offset = shirt.q - wrist[:3]
                    between = (np.abs(offset[:, axis]) < 0.003) & (np.abs(offset[:, 1 - axis]) < 0.009)
                    if not np.any(between & (offset[:, 2] >= 0.0) & (offset[:, 2] <= 0.017)):
                        raise ValueError(f"Empty grasp at step {frame}")
        if args.test:
            check_motion(np.array(positions), shirt)
            shirt.reset()
            np.testing.assert_array_equal(shirt.joints[:, :3], PARK)
            np.testing.assert_allclose(shirt.joints[:, 7:], OPEN)
            assert not any(shirt.closing)
            np.testing.assert_array_equal(shirt.state.particle_q.numpy(), shirt.start)
            np.testing.assert_array_equal(shirt.state.particle_qd.numpy(), 0.0)
            # With frictionless fingers the same trajectory must fail to lift the shirt.
            slippery = Shirt(args.drag, mu=0.0, mesh=args.mesh, iterations=args.iterations)
            for k in range(200 * SIM_HZ // TICKS + 1):
                slippery.playback(k)
                slippery.advance()
            if slippery.q[:, 2].max() > 0.15:
                raise ValueError("Check frictionless gripper control")

        return

    import pyglet  # noqa: PLC0415 - The simulation tests do not require a viewer.

    pyglet.options.headless = args.headless
    if args.headless:
        pyglet.options.headless_device = int(
            os.getenv("EGL_DEVICE_ID", os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")[0] or "0")
        )
    from newton_neural.examples.nedo_shirt_view import HEIGHT, WIDTH, View  # noqa: PLC0415 - Set EGL options first.

    camera = {"zoom": 0.96, "vertical_offset": 0.38} if args.mesh == 10000 else {}
    view = View(shirt.rest, shirt.faces, SIM_HZ, **camera)
    once = bool(args.test or args.headless or args.benchmark or args.video or args.evidence)
    if once:
        view.frame = 0
    else:
        view.controls(shirt, args.playback)
    print(
        f"{WIDTH}x{HEIGHT}, uncapped, {SIM_HZ} Hz simulation, {len(shirt.q)} particles, "
        f"{len(shirt.faces)} triangles, {args.iterations} iterations, FP16 network, CUDA graphs, "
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
            try:
                check_motion(trajectory, shirt)
            except MotionError as exc:
                # Keep diagnostic recordings of missed folds. Tests and benchmarks remain strict.
                if args.mesh != 10000 or args.test or not (args.video or args.evidence):
                    raise
                print(f"Experimental 10k replay failed motion checks: {exc}")
            if args.video or args.evidence:
                export_replay(view, args, trajectory, joint_history, rates)
    finally:
        view.window.close()


if __name__ == "__main__":
    main()
