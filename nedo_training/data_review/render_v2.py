"""Render the baseline rollouts of ``rollout_v2.py`` as H.264 videos, one per episode.

One video frame is one physical step. Cloth colour is the edge stretch (same scale as the
other animations). Ground is light grey, static colliders grey-blue, moving parts orange.

Output: ``site/video/v2/<name>_<id>.mp4``, a poster for each, and ``site/data/v2_<name>.json``.
"""

import argparse
import json

import numpy as np
from PIL import Image
import warp as wp

from common import REVIEW, SITE, write_json
from render_animations import Scene, Video, label

RAW = REVIEW / "raw" / "v2"
VIDEO = SITE / "video" / "v2"
COLORS = {"ground": (0.66, 0.68, 0.70), "none": (0.66, 0.68, 0.70), "jaw": (0.96, 0.52, 0.20), "pusher": (0.96, 0.52, 0.20),
          "gripper": (0.96, 0.52, 0.20)}
STATIC = (0.56, 0.63, 0.72)
BODY = (0.80, 0.74, 0.68)


def camera(points, width, height, *, yaw=35.0, pitch=28.0, margin=1.25):
    """Orthographic camera that looks down at ``points`` [N, 3] from the side."""
    up = np.array([0.0, 1.0, 0.0])
    angle, tilt = np.radians(yaw), np.radians(pitch)
    toward = np.array([np.sin(angle) * np.cos(tilt), np.sin(tilt), np.cos(angle) * np.cos(tilt)])
    right = np.cross(-toward, up)
    right /= np.linalg.norm(right)
    above = np.cross(right, -toward)
    centre = 0.5 * (points.min(0) + points.max(0))
    reach = np.abs((points - centre) @ np.stack((right, above), -1)).max(0)
    extent = float(max(2.0 * max(reach[1], reach[0] * height / width) * margin, 0.12))
    light = toward * 0.6 + above * 0.7 + right * 0.4
    return {"toward": toward, "forward": -toward, "right": right, "up": above, "light": light / np.linalg.norm(light),
            "extent": extent, "origin": centre + toward * 10.0}


def describe(meta):
    scene = meta["scene"]
    if meta["source"] != "unit_test":
        return scene.get("garment", "garment").replace("ccraft/", "").replace("::", " ")
    family = scene["family"]
    if family == "clamp":
        holder = scene["grippers"][0].replace("_", " ") if scene["grippers"] else scene["holder"].replace("jaw", "plates")
        return f"{scene['mode']} {scene['object']}: {scene['clamps']} x {holder}"
    if family == "solid":
        names = ", ".join(s["name"].split("_")[-1][:12] for s in scene["solids"])
        extra = {"under": " on cloth", "over": " + cloth over", "none": ""}[scene["cloth"]]
        return f"solid: {names}{extra}" + ("" if scene["action"] == "none" else f", {scene['action']}")
    if family == "push":
        return "push: " + "+".join(scene["modes"]) + f" on {scene['support']}"
    return f"drop: {scene['start']} on {scene['support']}" if scene["support"] != "none" else "free flight"


def summary(key, meta):
    """Numbers of one episode for the site; the residual is in edge lengths."""
    material, scene = meta["material"], meta["scene"]
    steps = meta["steps"]

    def finite(value):                      # a diverged episode can hold NaN or infinity; JSON has neither
        return value if value is None or np.isfinite(value) else None

    return {key: finite(value) if isinstance(value, float) else value for key, value in {
        "id": int(key), "label": describe(meta), "source": meta["source"], "family": scene.get("family", "garment"),
        "end": meta["end"], "steps": meta["steps_done"], "horizon": meta["horizon"], "dt": meta["dt"], "S": meta["S"],
        "vertices": meta["vertices"], "iterations": meta["iterations"], "friction": material["friction_coefficient"],
        "cloth_friction": meta["cloth_friction"], "damped": material["tri_kd"] > 0,
        "grippers": scene.get("grippers", []), "mode": scene.get("mode"), "object": scene.get("object"),
        "solids": [s["name"] for s in scene.get("solids", [])],
        "relative_p50": float(np.median([s["relative_p50"] for s in steps])) if steps else None,
        "relative_p95": float(np.median([s["relative_p95"] for s in steps])) if steps else None,
        "ratio_max": float(max(s["ratio_max"] for s in steps)) if steps else None,
        "clear_min": float(min(s["clear_min"] for s in steps)) if steps else None,
    }.items()}


def reference_states(name, key, camera_from):
    """Cloth and body states that set the camera: the first run of ``camera_from`` that finished this episode.

    With it, the videos of several weights on one scene share one view.
    """
    for other in camera_from:
        index = json.loads((RAW / other / "index.json").read_text())["episodes"]
        path = RAW / other / f"episode_{key}.npz"
        if key in index and index[key]["end"] == "completed" and path.exists():
            with np.load(path) as raw:
                return raw["cloth"], raw["body"]
    return None


def render(name, device, width, height, limit, shard, hold=12, camera_from=()):
    index = json.loads((RAW / name / "index.json").read_text())
    VIDEO.mkdir(parents=True, exist_ok=True)
    entries = []
    for order, (key, meta) in enumerate(index["episodes"].items()):
        path = RAW / name / f"episode_{key}.npz"
        if not path.exists() or order >= limit:
            entries.append(summary(key, meta))
            continue
        if order % shard[1] != shard[0]:
            continue
        with np.load(path) as raw:
            data = {k: raw[k] for k in raw.files}
        cloth, body = data["cloth"], data["body"]
        seen = reference_states(name, key, camera_from) or (cloth, body)
        scene = Scene(data["faces"], data["body_faces"], data["edges"], data["rest_edge_length"], cloth.shape[1], device)
        unit = meta["source"] == "unit_test"
        if unit:
            colors, focus, start = [], [seen[0].reshape(-1, 3)], 0
            vertex_start = 0
            for kind, faces in zip(meta["scene"]["colliders"], meta["scene"]["part_faces"]):
                colors += [COLORS.get(kind, STATIC)] * faces
                part = data["body_faces"][start:start + faces]
                if kind not in ("ground", "none"):
                    focus.append(seen[1][:, part.min():part.max() + 1].reshape(-1, 3))
                start += faces
            scene.body_colors = np.asarray(colors, np.float32)
            view = camera(np.concatenate(focus), width, height)
        else:
            scene.body_colors = np.tile(np.asarray(BODY, np.float32), (len(data["body_faces"]), 1))
            view = camera(np.concatenate((seen[0].reshape(-1, 3), seen[1][::8].reshape(-1, 3))), width, height, pitch=8.0)
        steps = len(cloth) - 1
        stem = f"{name}_{key}"
        video = Video(VIDEO / f"{stem}.mp4", width, height)
        lines = [describe(meta), f"S {meta['S']:.2g}   dt 1/{round(1 / meta['dt'])} s   {meta['vertices']} vertices"]
        for j in range(steps + 1):
            (frame,), _ = scene.draw(cloth[j], body[j], [view], width, height)
            frame = label(frame, lines, size=13)
            frame = label(frame, [f"step {j}/{meta['horizon']}"], top=False, size=12, colour=(90, 90, 90))
            if j == min(steps, max(1, steps // 2)):
                Image.fromarray(frame).save(VIDEO / f"{stem}.jpg", quality=86)
            video.add(frame, hold if j in (0, steps) else 1)
        video.close()
        entries.append(summary(key, meta) | {"video": f"video/v2/{stem}.mp4", "poster": f"video/v2/{stem}.jpg"})
        print("video", stem, describe(meta), steps, "steps", flush=True)
    if shard[1] > 1:                                                        # the shards are merged by --merge
        (RAW / name / f"entries_{shard[0]}.json").write_text(json.dumps(entries))
    else:
        write_json(f"v2_{name}.json", {"name": name, "episodes": entries})


def merge(name, shards):
    """One list in episode order from the lists of the shards (each has the unrendered episodes too)."""
    entries = {}
    for shard in range(shards):
        for entry in json.loads((RAW / name / f"entries_{shard}.json").read_text()):
            if "video" in entry or entry["id"] not in entries:
                entries[entry["id"]] = entry
    write_json(f"v2_{name}.json", {"name": name, "episodes": [entries[i] for i in sorted(entries)]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--width", type=int, default=400)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--limit", type=int, default=10 ** 9, help="episodes to render; the others keep their numbers")
    parser.add_argument("--shard", default="0/1", help="i/n: render every n-th episode, starting at i")
    parser.add_argument("--camera-from", default="", help="comma list of runs; the first that finished an episode sets its camera")
    parser.add_argument("--merge", type=int, default=0, help="merge the lists of this many shards; no rendering")
    args = parser.parse_args()
    if args.merge:
        for name in args.names:
            merge(name, args.merge)
        return
    wp.init()
    shard = tuple(int(x) for x in args.shard.split("/"))
    for name in args.names:
        render(name, "cuda:0", args.width, args.height, args.limit, shard,
               camera_from=[n for n in args.camera_from.split(",") if n])


if __name__ == "__main__":
    main()
