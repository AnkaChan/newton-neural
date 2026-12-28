"""Validate both recorded pulls and package a private, standalone shot review."""

import base64
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from arm import MESHES
from check_cloth import inspect_mesh
from check_hands import inspect_hands
from scipy.spatial.transform import Rotation

ROOT = Path("data/banquet/fingers")


def grip_report(data):
    """Require loaded thumb and index contacts from the pull through the final substep."""
    contact = data["contact"]
    mu = float(data["grip_mu"])
    if contact.shape != (36 * len(data["hands"]), 2, len(MESHES), 5) or not np.isfinite(contact).all():
        raise ValueError("Incomplete contact history")
    active = contact[756:, :, :2]
    minimum = active[..., 0].min(axis=0)
    if mu <= 0 or np.any(active[..., 2] < 1) or np.any(minimum <= 0):
        raise ValueError("Lost thumb or index contact")
    if np.any(contact[..., 3] > mu + 1.0e-5) or np.any(contact[..., 4]) or np.any(active[..., 1].max(axis=0) <= 0):
        raise ValueError("Invalid friction budget, contact overflow or missing tangential load")
    print("minimum thumb and index force (N)", minimum)
    pair = contact[1::36, :, :2]
    return {
        "normal": pair[..., 0].round(2).tolist(),
        "tangent": pair[..., 1].sum(axis=2).round(2).tolist(),
        "mu": mu,
    }


def check_zero():
    """Confirm both hands release with the same control and zero finger friction."""
    with np.load(ROOT / "pull.npz") as fast, np.load(ROOT / "zero.npz") as data:
        if any(
            fast[key] != data[key]
            for key in (
                "duration",
                "hand_thickness",
                "contact_ke",
                "contact_iters",
                "subdivision",
                "self_contact_margin",
            )
        ):
            raise ValueError("Control must match pull settings")
        history = data["contact"]
        if (
            float(data["grip_mu"]) != 0
            or not np.isfinite(history).all()
            or np.any(history[..., 1] > 1.0e-4)
            or np.any(history[756, :, :2, 2] == 0)
            or np.any(history[-1, :, :, 2])
            or data["cloth"][-1, :, :, 0].max() < 1.0
        ):
            raise ValueError("Invalid frictionless control")


def measure(name):
    if inspect_hands(name).any():
        raise ValueError(f"{name} has cloth-hand intersections")
    if inspect_mesh(name).any():
        raise ValueError(f"{name} has intersecting cloth triangles")
    with np.load(ROOT / f"{name}.npz") as data:
        margin = float(data["self_contact_margin"])
        if not all(np.isfinite(a).all() for a in data.values()):
            raise ValueError(f"{name} has a nonfinite state")
        grip = grip_report(data)
        cups = data["cups"]
        cloth = data["cloth"]
        water = data["water"]
        loads = data["load"]
        duration = float(data["duration"])
    frames = len(cups)
    if cups.shape != (frames, 22, 7) or water.shape != (frames, 3542, 3) or frames != 147:
        raise ValueError("Expected the two full three-tier takes")
    pose = cups[:, :14]
    rotation = Rotation.from_quat(pose[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(frames, 14, 3, 3)
    local = (water.reshape(frames, 14, -1, 3) - pose[:, :, None, :3]) @ rotation
    # Count samples beyond the rim radius or below the original bowl.
    outside = ((np.linalg.norm(local[:, :, :, :2], axis=3) > 0.05) | (local[:, :, :, 2] < 0.078)).sum(axis=(1, 2))
    tilt = np.degrees(np.arccos(np.clip(rotation[:, :, 2, 2], -1, 1))).max(axis=1)
    shift = np.linalg.norm(pose[:, :, :2] - pose[0, :, :2], axis=2).max(axis=1)
    clear = cloth[:, :, :, 0].max(axis=(1, 2)) < 0.67
    if not clear.any() or tilt[:21].max() > 2 or outside[:21].max() > 0:
        raise ValueError(f"Unstable start or incomplete pull in {name}")
    if name == "pull":
        x, y, z = cups[-1, :, :3].T
        if not np.all((x > 0.67) & (x < 1.59) & (abs(y) < 0.48) & (z > 0)) or tilt[-1] > 5 or outside[-1]:
            raise ValueError("Quick pull disturbed the setting")
    elif tilt.max() < 60 or outside[-1] < 253:
        raise ValueError("Slow pull did not tip the tower")
    print(
        name,
        "max tilt",
        tilt.max(),
        "final max shift in mm",
        shift[-1] * 1000,
        "first clear frame",
        np.argmax(clear),
        "outside",
        outside[-1],
        "max hand loads",
        np.linalg.norm(loads, axis=2).max(axis=0),
    )
    return {
        **grip,
        "margin": 1000 * margin,
        "duration": duration,
        "tilt": tilt.round(2).tolist(),
        "outside": outside.tolist(),
        "shift": (1000 * shift).round(1).tolist(),
    }


if __name__ == "__main__":
    check_zero()
    stats = {key: measure(key) for key in ["pull", "spill"]}
    template = Path(__file__).with_name("review.html").read_text()
    videos = {}
    for name in stats:
        for style in ["", "-hand", "-detail", "-detail-sph"]:
            key = name + style
            path = ROOT / f"{key}.mp4"
            count, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
            if count != 147 or abs(seconds - 147 / 24) > 0.05:
                raise ValueError(f"Incomplete preview {key}")
            videos[key] = base64.b64encode(path.read_bytes()).decode()
    page = template.replace("__STATS__", json.dumps(stats)).replace("__VIDEOS__", json.dumps(videos))
    (ROOT / "G1-review.html").write_text(page)
