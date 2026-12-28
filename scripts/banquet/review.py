"""Validate both recorded pulls and package a private, standalone shot review."""

import base64
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("data/banquet")


def measure(name):
    with np.load(ROOT / f"{name}.npz") as data:
        if not all(np.isfinite(a).all() for a in data.values()):
            raise ValueError(f"{name} has a nonfinite state")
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
        "max wrist loads",
        np.linalg.norm(loads, axis=2).max(axis=0),
    )
    return {
        "duration": duration,
        "tilt": tilt.round(2).tolist(),
        "outside": outside.tolist(),
        "shift": (1000 * shift).round(1).tolist(),
    }


if __name__ == "__main__":
    stats = {key: measure(key) for key in ["pull", "spill"]}
    template = Path(__file__).with_name("review.html").read_text()
    videos = {}
    for name in stats:
        for style in ["", "-detail", "-detail-sph"]:
            key = name + style
            path = ROOT / f"{key}.mp4"
            count, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
            if count != 147 or abs(seconds - 147 / 24) > 0.05:
                raise ValueError(f"Incomplete preview {key}")
            videos[key] = base64.b64encode(path.read_bytes()).decode()
    page = template.replace("__STATS__", json.dumps(stats)).replace("__VIDEOS__", json.dumps(videos))
    (ROOT / "G1-review.html").write_text(page)
