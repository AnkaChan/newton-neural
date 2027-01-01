# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure the grip and brush contacts, then assemble the native-rate preview."""

import argparse
import base64
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np
from demo_clock import FPS
from scipy.spatial.transform import Rotation
from wash_glove import forearm_frame, mount


def cuff_profile(root, skin, wrist, arm):
    """Follow one material line. Project out rotation around the forearm."""
    local = (skin[:-1, :1080] - wrist[:-1, None]) @ arm[:-1]
    axial = -local[..., 2]
    center = np.interp(axial, [0.0455, 0.0818, 0.1526], [0.00102, 0.00051, 0.00204])
    center[axial <= 0.0455] = 0.0
    radial = np.hypot(local[..., 0] - center, local[..., 1] / 0.912)
    lines = 1000 * np.stack((axial, radial), axis=-1).reshape(len(local), 27, 40, 2)
    # Choose the column with the greatest RMS movement from its initial pose.
    column = np.mean((lines - lines[:1]) ** 2, axis=(0, 1, 3)).argmax()
    samples = np.round(lines[:, :, column], 2)
    (root / "cuff.json").write_text(json.dumps(samples.tolist(), separators=(",", ":")))


def cuff_fit(skin, wrist, arm):
    """Measure both ends of the cuff in the local frame of the Onyx forearm."""
    seam = (skin[:, 1040:1080] - wrist[:, None]) @ arm
    rim = (skin[:, :40] - wrist[:, None]) @ arm
    station = 1.0 + rim[..., 2] / 0.288
    # Interpolate the forearm loft at each node, in elliptical coordinates.
    keys = [0.35, 0.47, 0.716, 0.842]
    assert station.min() >= keys[0] and station.max() <= keys[-1]
    radius = 0.051 * np.interp(station, keys, [0.994, 0.885, 0.707, 0.632])
    offset = 0.051 * np.interp(station, keys, [0.065, 0.04, 0.01, 0.02])
    gap = 1000 * (np.hypot(rim[..., 0] - offset, rim[..., 1] / 0.912) - radius)
    assert gap.min() > 0 and np.median(gap) < 12
    return {
        "seam_axial_range_mm": float(1000 * np.ptp(seam[..., 2], axis=0).mean()),
        "median_radial_gap_mm": float(np.median(gap)),
        "min_radial_gap_mm": float(gap.min()),
        "mean_axial_range_mm": float(1000 * np.ptp(rim[..., 2], axis=0).mean()),
    }


def opposition(d, pattern, skin):
    # The thumb is a sweep of 22 cross sections in both poses. Check the
    # centreline against the relaxed glove before testing the dynamic motion.
    thumb = d["region"] == 5

    def line(p):
        return p[..., thumb, :].reshape((*p.shape[:-2], 22, -1, 3)).mean(axis=-2)

    def length(points):
        return 1000 * np.linalg.norm(np.diff(points, axis=-2), axis=-1).sum(axis=-1)

    relaxed = length(line(pattern["open"]))
    closed = length(line(pattern["closed"]))
    assert abs(closed - relaxed) < 0.05 * relaxed
    z = d["axis"]
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    curve = (line(skin) - d["hand"][:, None]) @ np.stack((x, y, z), axis=-1)
    # Positive local Y is the palm side. The tip should stay next to the index.
    tip = curve[:, -1] * 1000
    assert (tip[:, 1] > 0).all() and (tip[:, 2] > 0).all()
    assert np.max(np.abs(length(curve) - relaxed)) < 0.05 * relaxed
    load = d["skin_load"][:, thumb].sum(axis=1)
    held = d["closure"] > 0.999
    assert np.all(load[held] > 0) and load[0] == 0
    return load, {
        "thumb_relaxed_mm": relaxed,
        "thumb_grasp_mm": closed,
        "thumb_min_palmar_tip_y_mm": tip[:, 1].min(),
        "thumb_normal_min_N": load[held].min(),
        "thumb_normal_max_N": load.max(),
        "thumb_contact_samples": int(np.count_nonzero(load)),
    }


def check_cup(q, rot, bristles):
    # The shell has a 5 mm rounded rim and a vertical wall at radius 89 mm.
    # Measure distance to the material surface, excluding the contact envelope.
    radial = np.linalg.norm(bristles[:, :, :2] - [-0.075, -0.314], axis=2)
    cup = np.hypot(radial - 0.089, np.maximum(0.0, bristles[:, :, 2] - 0.387)) - 0.005
    assert cup.min() > 0.0028
    # Compare sampled guard rings with the outside and top of the ceramic bowl.
    phi = np.arange(128) * 2 * np.pi / 128
    margin = np.inf
    for z, radius in [(-0.018, 0.089), (-0.017, 0.093), (-0.016, 0.094)]:
        rim = np.stack([radius * np.cos(phi), radius * np.sin(phi), phi * 0 + z], axis=1)
        guard = rim @ rot.transpose(0, 2, 1) + q[:, None, :3]
        x, y, h = guard.transpose(2, 0, 1)
        edge = (np.hypot(x / 0.205, y / 0.168) - 1.0) * 0.168
        gaps = np.maximum.reduce(
            [
                h - 0.418,
                (np.hypot(x / 0.218, y / 0.181) - 1.0) * 0.18,
                edge + 4.0 * (h - 0.418),
            ]
        )
        margin = min(margin, gaps.min())
    assert margin > 0
    return float(cup.min() * 1000)


def finger_profile(skin, load, region, body, rot):
    """Project the index finger along the brush axis in millimetres."""
    idx = region == 4
    local = (skin[:, idx] - body[:, None, :3]) @ rot
    ring = local.reshape(len(body), 21, 16, 3)
    # Opposite longitudinal rows, dorsal then palmar.
    outline = np.concatenate([ring[:, :, 2, :2], ring[:, ::-1, 10, :2]], axis=1)
    force = load[:, idx].reshape(len(body), 21, 16).sum(2)
    return [
        [xy.tolist(), f.tolist()]
        for xy, f in zip(np.round(1000 * outline, 2), np.round(force.astype(float), 3), strict=True)
    ]


def measure(root):
    d = np.load(root / "sim.npz")
    other = np.load(root / "free.npz")
    q = d["body"]
    rest = d["rest"]
    p = d["pos"]
    n = int(d["n"])
    first = int(d["first"])
    assert int(other["hz"]) == int(d["hz"]) and d["mu"] > 0 and other["mu"] == 0
    assert len(p) == len(q) == 16 * FPS + 1 and int(d["fps"]) == FPS
    assert all(np.isfinite(v).all() for v in (p, q, d["loads"]))
    samples = round(6.55 * FPS) + 1
    assert len(other["body"]) == samples
    for name in ("hand", "axis", "closure"):
        np.testing.assert_allclose(other[name], d[name][:samples])

    lid = np.load(root / "lid.npz")
    assert lid["hz"] == d["hz"]
    assert len(lid["angle"]) == len(lid["force"]) == len(lid["palm"]) == len(lid["rot"])
    assert np.ptp(lid["angle"][-FPS:]) < np.radians(0.01)
    assert np.all(lid["force"][-FPS:] == 0)
    control = np.load(root / "no_lid_contact.npz")
    count = 4 * FPS + 1
    assert len(lid["body"]) == len(lid["angle"]) == len(q)
    assert lid["gain"] == 1 and control["gain"] == 0 and control["hz"] == lid["hz"]
    assert len(control["angle"]) == count and not control["force"].any()
    for name in ("palm", "wrist", "rot", "arm"):
        np.testing.assert_allclose(lid[name][:count], control[name], atol=1e-8)
    angles = np.degrees(lid["angle"])
    free_angles = np.degrees(control["angle"])
    lift_force = lid["force"]
    # No camera-only time offsets. The first 0.35 seconds are at rest.
    lift_cut = int(np.flatnonzero(angles > 0.5)[0])
    wrist_path = lid["wrist"]
    np.testing.assert_allclose(wrist_path[:22] - wrist_path[0], 0, atol=1e-8)
    np.testing.assert_allclose(d["hand"][:22] - d["hand"][0], 0, atol=1e-8)
    travel = np.linalg.norm(np.diff(wrist_path[: lift_cut + 1], axis=0), axis=1).sum()
    assert 60 < lift_cut < 150 and travel > 0.2
    assert np.argmax(lift_force > 0.1) < lift_cut
    assert abs(angles[0]) < 1 and 93 < angles[-1] < 97 and lift_force.max() > 5
    assert np.abs(free_angles).max() < 1 and not lift_force[count:].any()
    left_skin = lid["pos"]
    assert left_skin.shape == (len(q), first - n, 3) and np.isfinite(left_skin).all()
    load = lid["contact"][:count]
    np.testing.assert_allclose(load.sum(1), lift_force[:count])
    displacement = 1000 * np.linalg.norm(left_skin[:count] - control["pos"], axis=2)
    seat_peak = int(lift_force.argmax())
    active = load[seat_peak] > 0
    assert active.sum() > 4 and displacement[seat_peak, active].mean() > 0.05
    assert np.isin(lid["region"][active], [1, 2, 3, 4, 5]).any()
    pivot_drift = 1000 * np.linalg.norm(lid["body"][:, :3] - [0.158, 0, 0.460], axis=1)
    assert pivot_drift.max() < 1
    response = np.stack(
        [
            free_angles,
            (load > 0).sum(1),
            np.max(np.where(load > 0, displacement, 0), axis=1),
        ],
        1,
    )
    (root / "lift.json").write_text(json.dumps(response.round(4).tolist(), separators=(",", ":")))
    assert np.argmax(angles > 90) < np.argmax(d["closure"] > 0.01)

    def rise(cache):
        poses = cache["body"]
        z = Rotation.from_quat(poses[:, 3:]).as_matrix()[:, 2, 2]
        head = poses[:, 2] - z * d["com"]
        return 1000 * (head[len(other["body"]) - 1] - head[0])

    held = rise(d)
    free = rise(other)
    assert held > 30 and abs(free) < 3 and other["loads"][-1, 4] > 1
    rot = Rotation.from_quat(q[:, 3:]).as_matrix()
    grip = q[:, :3] + rot[:, :, 2] * d["grip"]
    drift = 1000.0 * np.linalg.norm(grip - d["hand"], axis=1)
    target = q[:, None, :3] + np.einsum("ijk,nk->inj", rot, rest[:n])
    bends = 1000.0 * np.linalg.norm(p[:, 6:n:7] - target[:, 6::7], axis=2).max(1)
    centerlines = p[:, :n].reshape(len(p), -1, 7, 3)
    chord = centerlines[:, :, 6] - centerlines[:, :, 0]
    unit = chord / np.linalg.norm(chord, axis=2, keepdims=True)
    # Distance to each bundle's own chord removes rigid translation and rotation.
    bow = 1000 * np.linalg.norm(np.cross(centerlines - centerlines[:, :, :1], unit[:, :, None]), axis=3).max(
        axis=(1, 2)
    )
    peak = bow.argmax()
    tuft = int(
        np.linalg.norm(
            np.cross(centerlines[peak] - centerlines[peak, :, :1], unit[peak, :, None]),
            axis=2,
        )
        .max(1)
        .argmax()
    )
    span = slice(7 * tuft, 7 * tuft + 7)
    line = (p[:, span] - p[:, span.start : span.start + 1]) @ rot
    undeformed = rest[span] - rest[span.start]
    # One fixed plane in the brush frame. Keep the same tuft and metric scale.
    along = undeformed[-1] / np.linalg.norm(undeformed[-1])
    across = line[peak] - np.outer(line[peak] @ along, along)
    side = across[np.linalg.norm(across, axis=1).argmax()]
    plane = np.stack([along, side / np.linalg.norm(side)], axis=1)
    projection = np.round(1000 * line @ plane, 3)
    (root / "tuft.json").write_text(json.dumps(projection[:-1].tolist(), separators=(",", ":")))
    rubber = (p[:, n:first] - q[:, None, :3]) @ rot
    clearance = 1000 * np.linalg.norm(rubber[:, :, :2], axis=2).min() - 12
    assert clearance > 0 and bow.max() > 8 and bow[0] < 3
    with np.load(root / "glove.npz") as pattern:
        np.testing.assert_allclose(d["rest"][n:first], pattern["flat"], atol=1.0e-7)
        assert np.ptp(pattern["flat"][:, 1]) < 0.045
        assert np.ptp(pattern["flat"][:, 1]) < 0.4 * np.ptp(pattern["closed"][:, 1])
        thumb_load, thumb_metrics = opposition(d, pattern, p[:, n:first])
    profile = finger_profile(p[:, n:first], d["skin_load"], d["region"], q, rot)
    (root / "index_finger.json").write_text(json.dumps(profile[226:377], separators=(",", ":")))
    water = p[:, first:]

    def gap(a):
        # Above the rim, the side wall ends and the top surface takes over.
        return np.maximum(
            a[:, :, 2] - 0.418,
            np.minimum(
                a[:, :, 2] - 0.235,
                0.055 + 0.58 * (a[:, :, 2] - 0.235) - np.hypot(a[:, :, 0], a[:, :, 1] / 0.84),
            ),
        )

    rim = gap(water).min()
    start = int(d["start"] * FPS)
    brush = gap(p[start:, :n]).min()
    wall, normal, vertical, water_force, rack = d["loads"].T
    holding = d["closure"] > 0.999
    assert normal[0] == 0 and 2 < rack[0] < 3 and rack[start:].max() < 0.01
    assert drift[holding].max() < 10
    assert np.argmax(normal > 5) < np.argmax(rack < 0.1) < start
    assert q[start, 2] - q[0, 2] > 0.20
    assert normal[holding].min() > 0 and wall.max() > 1 and (wall > 0.1).sum() > FPS
    assert water_force.max() > 1 and bends.max() > 5
    assert rim > 0 and brush > 0
    _, elbow, wrist = mount(d["hand"], d["axis"])
    cuff_profile(root, p[:, n:first], wrist, forearm_frame(elbow, wrist))
    left_fit = cuff_fit(left_skin, lid["wrist"], lid["arm"])
    out = {
        "right_cuff": cuff_fit(p[:, n:first], wrist, forearm_frame(elbow, wrist)),
        "left_cuff": left_fit,
        **thumb_metrics,
        "skin_vertices": first - n,
        "tufts": n // 7,
        "min_glove_node_handle_clearance_mm": clearance,
        "peak_bow_mm": bow.max(),
        "bundle_index": tuft,
        "frame_peak_bow": int(np.argmax(bow)),
        "initial_bow_mm": bow[0],
        "physics_hz": int(d["hz"]),
        "fps": FPS,
        "steps_per_frame": int(d["hz"]) // FPS,
        "water_particles": water.shape[1],
        "high_water_particles_15_5s": int(np.count_nonzero(water[round(15.5 * FPS), :, 2] > 0.360)),
        "water_above_rim_at_end": int(np.count_nonzero(water[-1, :, 2] > 0.418)),
        "nominal_litres": water.shape[1] * 0.007**3 * 1000,
        "sampled_min_water_center_basin_margin_mm": 1000 * rim,
        "sampled_min_bundle_center_basin_margin_mm": 1000 * brush,
        "sampled_bristle_to_cup_mm": check_cup(q, rot, p[:, :n]),
        "flat_envelope_mm": np.ptp(d["rest"][n:first, 1]) * 1000,
        "grip_mu": float(d["mu"]),
        "lift_test_time_s": (len(other["body"]) - 1) / FPS,
        "brush_rise_mm": held,
        "zero_mu_brush_rise_mm": free,
        "seat_angle_deg": angles[-1],
        "lift_cut_frame": lift_cut,
        "reach_travel_mm": travel * 1000,
        "seat_peak_force_N": lift_force.max(),
        "no_hand_seat_max_deg": abs(free_angles).max(),
        "seat_pivot_drift_mm": pivot_drift.max(),
        "left_glove_vertices": left_skin.shape[1],
        "seat_peak_frame": seat_peak,
        "seat_peak_nodes": int(active.sum()),
        "seat_peak_mean_displacement_mm": displacement[seat_peak, active].mean(),
        "seat_peak_max_displacement_mm": displacement[seat_peak, active].max(),
        "rack_initial_N": rack[0],
        "rack_release_s": np.argmax(rack < 0.1) / FPS,
        "max_grip_offset_mm": drift[holding].max(),
        "peak_bundle_wall_sum_N": wall.max(),
        "contact_seconds_above_0_1N": np.sum(wall[:-1] > 0.1) / FPS,
        "peak_tip_offset_mm": bends.max(),
        "peak_grip_normal_sum_N": normal.max(),
        "last_water_particles_above_400mm": int((water[-1, :, 2] > 0.4).sum()),
    }
    report = json.dumps(out, default=float, indent=2)
    print(report)
    (root / "audit.json").write_text(report + "\n")
    np.savetxt(
        root / "trace.csv",
        np.column_stack(
            [
                np.arange(len(q)) / FPS,
                wall,
                normal,
                vertical,
                water_force,
                drift,
                bends,
                bow,
                thumb_load,
                angles,
                lift_force,
                rack,
                d["closure"],
            ]
        ),
        header="time_s,wall_sum_N,grip_normal_sum_N,friction_vertical_N,water_bundle_sum_N,grip_offset_mm,max_tip_offset_mm,max_bow_mm,thumb_normal_N,lid_angle_deg,lid_contact_N,rack_support_N,finger_closure",
        fmt="%.6f",
        delimiter=",",
        comments="",
    )


def encode(root):
    audit = json.loads((root / "audit.json").read_text())
    cut_seconds = audit["lift_cut_frame"] / FPS
    movie = root / "NeDO-Scrub-1080p60.mp4"
    frames = root / "frames"
    assert sorted(frames.glob("*.png")) == [frames / f"{i:04d}.png" for i in range(16 * FPS)]
    subprocess.run(
        [
            ff.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(frames / "%04d.png"),
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-threads",
            "12",
            "-crf",
            "15",
            "-force_key_frames",
            f"{cut_seconds:.6f},3.000000,3.766667,6.283333,7.433333,10.266667,11.516667,13.566667,15.083333",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        check=True,
    )
    assert ff.count_frames_and_secs(str(movie)) == (16 * FPS, 16.0)
    stream = ff.read_frames(str(movie))
    metadata = next(stream)
    stream.close()
    assert metadata["fps"] == FPS and metadata["size"] == (1920, 1080)

    page = Path(__file__).with_name("scrub.html").read_text()
    comparison = root / "particles.mp4"
    if not comparison.is_file():
        start = page.index('<section class="lab" id="wash">')
        page = page[:start] + page[page.index("</section>", start) + len("</section>") :]
    else:
        assert ff.count_frames_and_secs(str(comparison)) == (6 * FPS, 6.0)
        counts = json.loads(comparison.with_suffix(".json").read_text())
        sample = round(5.5 * FPS)
        assert counts["after"][sample] == audit["high_water_particles_15_5s"]
        page = page.replace("/*BEFORE*/", str(counts["before"][sample]))

    for view in ("Palm", "Thumb", "Back", "Flat", "Extended", "Flexed"):
        jpg = subprocess.check_output(
            [
                ff.get_ffmpeg_exe(),
                "-v",
                "error",
                "-i",
                str(root / (view + ".png")),
                "-vf",
                "scale=720:540",
                "-frames:v",
                "1",
                "-q:v",
                "2",
                "-c:v",
                "mjpeg",
                "-f",
                "image2pipe",
                "-",
            ]
        )
        page = page.replace("/*" + view + "*/", base64.b64encode(jpg).decode())
    trace = np.loadtxt(root / "trace.csv", delimiter=",", skiprows=1)
    assert len(trace) == 16 * FPS + 1
    page = (
        page.replace("/*CUFF*/", (root / "cuff.json").read_text())
        .replace("/*LIFT*/", (root / "lift.json").read_text())
        .replace("/*TUFT*/", (root / "tuft.json").read_text())
        .replace("/*FINGER*/", (root / "index_finger.json").read_text())
        .replace("/*AUDIT*/", (root / "audit.json").read_text())
        .replace("/*TRACE*/", json.dumps(trace[:-1].tolist(), separators=(",", ":")))
        .replace("/*VIDEO*/", base64.b64encode(movie.read_bytes()).decode())
    )
    (root / "NeDO-Scrub.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--film", action="store_true")
    args = parser.parse_args()
    measure(args.run)
    if args.film:
        encode(args.run)
