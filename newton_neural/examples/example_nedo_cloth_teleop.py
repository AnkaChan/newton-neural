# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Grasp and fold a T-shirt on a table with the packaged NeDO deformable optimizer.

Success criteria:
- The shirt starts bunched, clears the table, spreads out and folds to less than 28 cm in depth.
- The resting shirt moves less than 0.15 mm RMS per video frame.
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
LEAD = 2 * TICKS
FRAMES = 11 * SIM_HZ
STILLS = (
    0,
    SIM_HZ,
    *(
        (t + LEAD) * SIM_HZ // TICKS
        for t in (9, 25, 48, 76, 108, 140, 167, 174, 188, 216, 248, 275, 299, 304, 320, 359)
    ),
)
CELL = 0.008
# Frame, half span, fore-aft position and height in metres.
UNFOLD = (
    (42, 0.13, -0.055, 0.27),
    (76, 0.161, -0.205, 0.45),
    (92, 0.161, -0.195, 0.42),
    (126, 0.16, 0.055, 0.25),
    (163, 0.162, 0.238, 0.024),
)
FOLD = ((218, 0.16, -0.145, 0.135), (248, 0.16, 0.014, 0.195), (280, 0.16, 0.154, 0.108), (298, 0.16, 0.212, 0.04))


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
        delta = targets[h] + offset[i] - q[i]
        # A velocity servo capped at 1 m/s leaves position updates to the contact solver.
        step = delta * wp.min(0.32, dt / wp.max(wp.length(delta), 1.0e-7))
        velocity[i] = step / dt
    else:
        # Dampen relative motion along cloth edges. Separate layers in contact can still slide.
        delta_v = wp.vec3(0.0)
        for j in range(starts[i], starts[i + 1]):
            delta_v += qd[neighbors[j]] - qd[i]
        velocity[i] = (qd[i] + 0.55 * delta_v / float(starts[i + 1] - starts[i])) * (1.0 - dt * drag)


class Shirt:
    """Step the two panels as one garment. Only the hand targets change during graph playback."""

    def __init__(self, drag=4.0):
        self.rest, self.faces = shirt()
        # Store the one-ring neighbors in contiguous rows for the velocity update.
        edges = np.vstack([self.faces[:, pair] for pair in ([0, 1], [1, 2], [2, 0])])
        src, dst = np.unique(np.vstack((edges, edges[:, ::-1])), axis=0).T
        self.neighbors = wp.array(dst, dtype=int)
        self.starts = wp.array(np.r_[0, np.bincount(src).cumsum()], dtype=int)
        b = newton.ModelBuilder()
        b.add_ground_plane(cfg=shape_cfg(ke=100.0))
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
        # Warm up on the actual crumple so that the table contacts are valid.
        self.start = np.load(Path(__file__).with_name("nedo_shirt_start.npy"))
        self.state.particle_q.assign(self.start)
        self.simulate()
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph
        self.reset()

    def simulate(self):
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
        wp.copy(self.state.particle_q, self.next.particle_q)

    def reset(self):
        self.goals.fill(0.0)
        self.ids.fill(-1)
        self.hand.assign(self.ids)
        self.solver.reset(self.state)
        self.state.particle_q.assign(self.start)
        self.state.particle_qd.zero_()
        self.q = self.start.copy()

    def grip(self, h, i):
        """Pinch a small volume, including both layers when close. None opens this hand."""
        self.ids[self.ids == h] = -1
        if i is not None:
            mask = (np.linalg.norm(self.q - self.q[i], axis=1) < 0.021) & (self.ids < 0)
            self.ids[mask] = h
            self.offset[mask] = self.q[mask] - self.q[i]
            self.local.assign(self.offset)
            self.goals[h] = self.q[i]
        self.hand.assign(self.ids)

    def advance(self):
        self.targets.assign(self.goals)
        wp.capture_launch(self.graph)
        # One synchronized read per displayed frame for GL and picking, outside the simulation graph.
        self.q = self.state.particle_q.numpy()

    def release(self):
        for h in range(2):
            self.grip(h, None)

    def playback(self, k):
        """Use material landmarks to pick. Only the two goals follow scripted paths."""
        k = k * TICKS / SIM_HZ - LEAD
        if k in (168, 300):
            self.release()
        if 10 <= k < 168:
            start, y, path = 10, 0.2, UNFOLD
        elif 190 <= k < 300:
            start, y, path = 190, -0.2, FOLD
        else:
            return
        if k == start:
            for h, x in enumerate((-0.16, 0.16)):
                self.grip(h, np.linalg.norm(self.rest[:, :2] - (x, y), axis=1).argmin())
            self.origin = self.goals.copy()
        p0 = self.origin
        for t, x, y, z in path:
            p1 = np.array([[-x, y, z], [x, y, z]])
            u = min((k - start) / (t - start), 1.0)
            self.goals[:] = p0 + (p1 - p0) * u * u * (3 - 2 * u)
            if k <= t:
                break
            start, p0 = t, p1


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
    lift, spread = [(t + LEAD) * SIM_HZ // TICKS for t in (76, 188)]
    z = trajectory[:, :, 2]
    print(
        f"Lowest point {z.min() * 1000:.2f} mm, peak edge extension {(stretch.max() - 1) * 100:.1f}%, "
        f"p99 extension {(np.percentile(stretch, 99) - 1) * 100:.2f}%"
    )
    span = np.ptp(trajectory, axis=1)
    print("XYZ spans in metres at reset, spread and finish", span[[0, spread, -1]].round(3))
    # Also check every step so oscillations cannot hide between video samples.
    for hold in (trajectory[SIM_HZ : 2 * SIM_HZ], trajectory[-SIM_HZ // 2 :]):
        for hz, limit_mm in ((SIM_HZ, 0.05), (VIDEO_FPS, 0.15)):
            motion = np.diff(hold[:: SIM_HZ // hz], axis=0)
            rms_mm = 1000 * np.sqrt(np.mean(np.sum(motion**2, axis=2)))
            print(f"Resting displacement at {hz} Hz: {rms_mm:.3f} mm RMS")
            if rms_mm > limit_mm:
                raise ValueError(f"Resting displacement exceeds {limit_mm} mm RMS at {hz} Hz")
    if (
        z.min() < 0
        or z[lift].min() < 0.025
        or span[0, 1] > 0.28
        or span[spread, 1] < 0.32
        or span[-1, 1] > 0.28
        or stretch.max() > 1.5
    ):
        raise ValueError("Check table contact, lift, spread, fold or stretch")


def export_replay(view, args, positions, hands, rates):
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
                view.draw(positions[frame], hands[frame], frame, rate)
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
        for frame in range(FRAMES):
            shirt.playback(frame)
            shirt.advance()
            positions.append(shirt.q)
        if args.test:
            check_motion(np.array(positions), shirt)
            shirt.reset()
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
        view.draw(shirt.q, shirt.ids, 0, None)
        view.present()
        sim, render, positions, intervals = [], [], [], []
        hands, rates = [], []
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
            view.draw(shirt.q, shirt.ids, frame, rate)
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
                    hands.append(shirt.ids.copy())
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
                export_replay(view, args, trajectory, hands, rates)
    finally:
        view.window.close()


if __name__ == "__main__":
    main()
