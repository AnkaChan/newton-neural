"""Render the animations of the site as H.264 videos.

Three sets, all drawn with the ray caster of ``render_examples.py`` (same colours):

* ``pool``     one video, 12 tiles: the episodes of each pool slot, one after the other, as
               recorded by ``capture_animations.py``. One video frame is one physical step.
* ``garment``  one video per garment: the longest recorded episode, front and back.
* ``motion``   one video per body motion: a garment skinned to a random body over the whole
               motion at 30 Hz. This is not a simulation. Each frame is a possible start state.

Output: ``site/video/*.mp4``, poster images, and ``site/data/animations.json``.

Needs ffmpeg with libx264: ``NEDO_FFMPEG``, or ``ffmpeg`` on the path, or the binary of the
``imageio-ffmpeg`` wheel in ``~/.cache/nedo-data-review/tools``.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import warp as wp

from common import IMG, REVIEW, SITE, load_training_config, write_json
from render_examples import BODY_COLOR, CMAP, STRETCH, UP, facing

VIDEO = SITE / "video"
ANIM = REVIEW / "raw" / "anim"
BACKGROUND = (1.0, 1.0, 1.0)
FONT = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")
INK, ACCENT, BAR = (25, 25, 25), (244, 114, 48), (37, 125, 224)


@wp.kernel
def cast_rgb(mesh: wp.uint64, origin: wp.vec3, right: wp.vec3, up: wp.vec3, forward: wp.vec3, light: wp.vec3,
             background: wp.vec3, width: int, height: int, extent: float,
             colors: wp.array[wp.vec3], image: wp.array[wp.vec3]):
    pixel = wp.tid()
    column, row = pixel % width, pixel // width
    u = (float(column) + 0.5) / float(width) - 0.5
    v = 0.5 - (float(row) + 0.5) / float(height)
    start = origin + right * (u * extent * float(width) / float(height)) + up * (v * extent)
    hit = wp.mesh_query_ray(mesh, start, forward, 1.0e3)
    color = background
    if hit.result:
        color = colors[hit.face] * (0.35 + 0.65 * wp.abs(wp.dot(hit.normal, light)))
    image[pixel] = color


def find_ffmpeg():
    candidates = [os.environ.get("NEDO_FFMPEG"), shutil.which("ffmpeg")]
    candidates += sorted(str(p) for p in (Path.home() / ".cache/nedo-data-review/tools/imageio_ffmpeg/binaries").glob("ffmpeg*"))
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise FileNotFoundError("no ffmpeg found; set NEDO_FFMPEG")


class Video:
    """H.264 file from RGB frames [height, width, 3] uint8."""

    def __init__(self, path, width, height, fps=30):
        self.path, self.count = path, 0
        self.process = subprocess.Popen(
            [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "medium",
             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def add(self, frame, repeat=1):
        data = np.ascontiguousarray(frame).tobytes()
        for _ in range(repeat):
            self.process.stdin.write(data)
        self.count += repeat

    def close(self):
        self.process.stdin.close()
        if self.process.wait():
            raise RuntimeError(f"ffmpeg failed for {self.path}")
        return self.count


class Scene:
    """One cloth mesh on one body mesh; the vertex positions change from frame to frame."""

    def __init__(self, faces, body_faces, edges, rest_edge_length, cloth_vertices, device):
        self.device, self.cloth_faces, self.edges, self.rest = device, faces, edges, rest_edge_length
        self.faces = np.concatenate((faces, body_faces + cloth_vertices)).astype(np.int32)
        self.body_colors = np.tile(BODY_COLOR, (len(body_faces), 1))
        self.degree = np.bincount(edges.ravel(), minlength=cloth_vertices).clip(1)
        self.indices = wp.array(self.faces.flatten(), dtype=int, device=device)

    def ratios(self, cloth):
        return np.linalg.norm(cloth[self.edges[:, 1]] - cloth[self.edges[:, 0]], axis=-1) / self.rest

    def draw(self, cloth, body, cameras, width, height, samples=2):
        """RGB images [height, width, 3] uint8 of one state, one for each camera."""
        ratio = self.ratios(cloth)
        count = len(cloth)
        stretch = (np.bincount(self.edges[:, 0], ratio, count) + np.bincount(self.edges[:, 1], ratio, count)) / self.degree
        colors = np.concatenate((CMAP(STRETCH(stretch[self.cloth_faces].mean(-1)))[:, :3], self.body_colors)).astype(np.float32)
        mesh = wp.Mesh(points=wp.array(np.concatenate((cloth, body)).astype(np.float32), dtype=wp.vec3, device=self.device),
                       indices=self.indices)
        face_colors = wp.array(colors, dtype=wp.vec3, device=self.device)
        w, h = width * samples, height * samples
        images = []
        for camera in cameras:
            image = wp.zeros(w * h, dtype=wp.vec3, device=self.device)
            wp.launch(cast_rgb, w * h, inputs=[
                mesh.id, wp.vec3(*camera["origin"]), wp.vec3(*camera["right"]), wp.vec3(*camera["up"]),
                wp.vec3(*camera["forward"]), wp.vec3(*camera["light"]), wp.vec3(*BACKGROUND), w, h, camera["extent"],
                face_colors, image], device=self.device)
            pixels = image.numpy().reshape(height, samples, width, samples, 3).mean((1, 3))
            images.append((pixels.clip(0, 1) * 255 + 0.5).astype(np.uint8))
        return images, ratio


def make_camera(body, points, width, height, *, back=False, yaw=25.0, pitch=8.0, margin=1.2, centre=None):
    """Orthographic camera that looks at the front (or back) of ``body`` and frames ``points`` [..., 3]."""
    front = facing(body) * (-1.0 if back else 1.0)
    side = np.cross(UP, front)
    angle, tilt = np.radians(yaw), np.radians(pitch)
    toward = np.cos(tilt) * (np.cos(angle) * front + np.sin(angle) * side) + np.sin(tilt) * UP
    forward = -toward
    right = np.cross(forward, UP)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    points = points.reshape(-1, 3)
    if centre is None:
        centre = 0.5 * (points.min(0) + points.max(0))
        offsets = points - centre
    else:                                                # ``points`` are already relative to a moving centre
        offsets, centre = points, np.asarray(centre)
    reach = np.abs(offsets @ np.stack((right, up), -1)).max(0)
    extent = float(np.clip(2.0 * max(reach[1], reach[0] * height / width) * margin, 0.6, 2.8))
    light = toward * 0.8 + up * 0.5 + right * 0.35
    return {"toward": toward, "forward": forward, "right": right, "up": up, "light": light / np.linalg.norm(light),
            "extent": extent, "origin": centre + toward * 10.0}


def moved(camera, centre):
    return {**camera, "origin": np.asarray(centre) + camera["toward"] * 10.0}


def label(frame, lines, *, size=15, top=True, colour=INK):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, size)
    y = 6 if top else frame.shape[0] - 6 - (size + 4) * len(lines)
    for line in lines:
        draw.text((8, y), line, fill=colour, font=font, stroke_width=2, stroke_fill=(255, 255, 255))
        y += size + 4
    return np.asarray(image)


def load_episode(episode_id):
    with np.load(ANIM / f"episode_{episode_id}.npz") as raw:
        return {key: raw[key] for key in raw.files}


def short(garment):
    return garment.replace("ccraft/", "").replace("::", " ")


def slug(garment):
    return garment.replace("/", "_").replace("::", "_")


def colorbar():
    fig = plt.figure(figsize=(4.2, 0.55), dpi=140)
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=STRETCH, cmap=CMAP), cax=fig.add_axes([0.04, 0.62, 0.92, 0.26]),
                       orientation="horizontal")
    bar.set_label("edge length / rest length", fontsize=8, labelpad=1)
    bar.ax.tick_params(labelsize=7)
    fig.savefig(IMG / "stretch_colorbar.png", facecolor="white")
    plt.close(fig)


def garment_videos(index, device, width=420, height=560, hold=24):
    entries = []
    for garment, episode_id in index["garment"].items():
        meta, data = index["episodes"][str(episode_id)], load_episode(episode_id)
        cloth, body = data["cloth"], data["body"]
        scene = Scene(data["faces"], data["body_faces"], data["edges"], data["rest_edge_length"], cloth.shape[1], device)
        cameras = [make_camera(body[0], cloth, width, height, back=back) for back in (False, True)]
        steps, dt = len(cloth) - 1, meta["dt"]
        name = f"garment_{slug(garment)}"
        video = Video(VIDEO / f"{name}.mp4", 2 * width, height)
        p99, largest = [], []
        for j in range(steps + 1):
            (front, back), ratio = scene.draw(cloth[j], body[j], cameras, width, height)
            p99.append(float(np.percentile(ratio, 99)))
            largest.append(float(ratio.max()))
            frame = np.concatenate((front, back), 1)
            text = ("start state: garment skinned to the body, zero velocity" if j == 0
                    else f"step {j} of {steps}    t = {j * dt * 1000:.0f} ms")
            frame = label(frame, [f"{short(garment)}    {text}"])
            frame = label(frame, ["front" + " " * 78 + "back"], top=False, size=13, colour=(90, 90, 90))
            if j == 0:
                Image.fromarray(frame).save(VIDEO / f"{name}.jpg", quality=88)
            video.add(frame, hold if j in (0, steps) else 1)
        frames = video.close()
        entries.append({"garment": garment, "video": f"video/{name}.mp4", "poster": f"video/{name}.jpg", "episode": episode_id,
                        "steps": steps, "seconds": steps * dt, "frames": frames, "hold": hold, "motion": meta["motion"],
                        "start_frame": meta["start_frame"], "iterations": meta["iterations"], "material": meta["material"],
                        "betas_norm": float(np.linalg.norm(meta["betas"])), "vertices": meta["vertices"],
                        "p99_start": p99[0], "p99_end": p99[-1], "max_start": largest[0], "max_end": largest[-1]})
        print("garment video", garment, steps, "steps", flush=True)
    return entries


def pool_video(index, device, width=300, height=400, columns=4):
    total = index["pool_frames"]
    slots = sorted(index["pool"], key=int)
    tiles = np.zeros((len(slots), total, height, width, 3), np.uint8)
    streams = []
    for row, slot in enumerate(slots):
        cursor, stream = 0, []
        for episode_id in index["pool"][slot]:
            if cursor >= total:
                break
            meta, data = index["episodes"][str(episode_id)], load_episode(episode_id)
            cloth, body = data["cloth"], data["body"]
            scene = Scene(data["faces"], data["body_faces"], data["edges"], data["rest_edge_length"], cloth.shape[1], device)
            camera = make_camera(body[0], cloth, width, height)
            steps = meta["horizon"]
            shown = 0
            for j in range(len(cloth)):
                if cursor >= total:
                    break
                (frame,), _ = scene.draw(cloth[j], body[j], [camera], width, height)
                frame = label(frame, [short(meta["garment"]), "new episode: start state" if j == 0 else f"step {j} of {steps}"],
                              size=13, colour=ACCENT if j == 0 else INK)
                frame = frame.copy()
                frame[-5:] = 235
                frame[-5:, :max(1, round(width * j / steps))] = BAR                    # progress inside the episode
                if j == 0:
                    frame[:4], frame[-4:], frame[:, :4], frame[:, -4:] = ACCENT, ACCENT, ACCENT, ACCENT
                frame[:, -1] = 215
                frame[-1] = 215
                tiles[row, cursor] = frame
                cursor += 1
                shown += 1
            stream.append({"episode": episode_id, "garment": meta["garment"], "horizon": steps, "end": meta["end"],
                           "frames_shown": shown})
        streams.append({"slot": int(slot), "episodes": stream})
        print("pool slot", slot, len(stream), "episodes", flush=True)
    rows = -(-len(slots) // columns)
    video = Video(VIDEO / "pool.mp4", columns * width, rows * height)
    for f in range(total):
        canvas = np.full((rows * height, columns * width, 3), 255, np.uint8)
        for k in range(len(slots)):
            r, c = divmod(k, columns)
            canvas[r * height:(r + 1) * height, c * width:(c + 1) * width] = tiles[k, f]
        if f == 0:
            Image.fromarray(canvas).save(VIDEO / "pool.jpg", quality=88)
        video.add(canvas)
    frames = video.close()
    horizons = [e["horizon"] for s in streams for e in s["episodes"]]
    return {"video": "video/pool.mp4", "poster": "video/pool.jpg", "frames": frames, "slots": streams,
            "episodes": len(horizons), "horizon_counts": {str(h): horizons.count(h) for h in sorted(set(horizons))}}


def motion_videos(device, seed, width=300, height=400, limit=None):
    """A garment skinned to a random body over each whole motion. Not a simulation."""
    from leco._src.data._smpl import body_vertices, garment_vertices
    from leco._src.data.garments import GarmentDataset

    config, _ = load_training_config()
    dataset = GarmentDataset(config.data, config.seed)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(dataset.names), generator=generator).tolist()
    low, high = config.data.body_shape_range
    entries = []
    for number, (path, (pose, translation)) in enumerate(zip(dataset.paths, dataset.motions)):
        if limit is not None and number >= limit:
            break
        garment_name = dataset.names[order[number % len(order)]]
        garment = dataset.garments[garment_name]
        betas = low + (high - low) * torch.rand((1, 10), generator=generator)
        shape = betas.expand(len(pose), -1)
        gender = garment["gender"]
        body, body_faces = body_vertices(Path(config.data.smpl_model), pose, shape, translation, gender=gender)
        cloth = garment_vertices(config.data.smpl_model, garment["lbs"], pose, shape, gender=gender) + translation[:, None]
        body, cloth = body.numpy().astype(np.float32), cloth.numpy().astype(np.float32)
        faces = garment["faces"].numpy().astype(np.int32)
        pairs = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), 1)
        edges = np.unique(pairs, axis=0)
        rest = garment["rest_pos"].numpy().astype(np.float32)
        rest_length = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=-1)
        scene = Scene(faces, body_faces.numpy().astype(np.int32), edges, rest_length, cloth.shape[1], device)
        # The camera follows the body; a moving average keeps it steady.
        centres = 0.5 * (body.min(1) + body.max(1))
        kernel = np.ones(15) / 15
        padded = np.pad(centres, ((7, 7), (0, 0)), mode="edge")
        centres = np.stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(3)], -1)
        camera = make_camera(body[0], body - centres[:, None], width, height, centre=centres[0], margin=1.05)
        name = f"motion_{path.stem}"
        video = Video(VIDEO / f"{name}.mp4", width, height)
        frames, p99 = len(cloth), []
        for j in range(frames):
            (frame,), ratio = scene.draw(cloth[j], body[j], [moved(camera, centres[j])], width, height)
            p99.append(float(np.percentile(ratio, 99)))
            frame = label(frame, [path.stem.replace("dress_shape01_", "motion "), short(garment_name)], size=13)
            frame = label(frame, [f"frame {j} of {frames - 1}    {j / 30:.1f} s"], size=12, top=False, colour=(90, 90, 90))
            if j == 0:
                Image.fromarray(frame).save(VIDEO / f"{name}.jpg", quality=85)
            video.add(frame)
        video.close()
        speed = np.linalg.norm(np.diff(body, axis=0), axis=-1).max(1) * 30
        entries.append({"motion": path.stem, "garment": garment_name, "video": f"video/{name}.mp4", "poster": f"video/{name}.jpg",
                        "frames": frames, "seconds": (frames - 1) / 30, "betas_norm": float(betas.norm()),
                        "p99_median": float(np.median(p99)), "p99_max": float(np.max(p99)),
                        "body_speed_max": float(speed.max())})
        print("motion video", path.stem, frames, "frames", flush=True)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", default="pool,garment,motion")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--limit", type=int, default=None, help="render only the first motions (for a quick test)")
    args = parser.parse_args()
    wp.config.quiet = True
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    VIDEO.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    colorbar()
    index = json.loads((ANIM / "index.json").read_text())
    path = SITE / "data" / "animations.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    result["capture"] = {key: index[key] for key in ("iterations", "training_step", "seed", "pool_frames", "episodes_started")}
    sets = args.sets.split(",")
    if "pool" in sets:
        result["pool"] = pool_video(index, device)
    if "garment" in sets:
        result["garments"] = garment_videos(index, device)
    if "motion" in sets:
        result["motions"] = motion_videos(device, args.seed, limit=args.limit)
    write_json("animations.json", result)


if __name__ == "__main__":
    main()
