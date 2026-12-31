"""Sample motion-onset windows with garments fitted to the actual SOMA start pose."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .sequence import Sequence


def interpolate(frames, steps, dt):
    """Cubic interpolation at the physical timestep. The preceding pose is stationary."""
    t = torch.arange(steps + 1, dtype=torch.float64) * (30 * dt)
    if t[-1] > len(frames) - 1 + 1e-8:
        raise ValueError("SOMA window shorter than requested horizon")
    # Accelerate the clip clock from zero to 30 Hz over two source frames.
    # This costs one frame of playback and avoids a sudden pull at a waistband.
    t = torch.where(t < 2, t.square() / 4, t - 1)
    i = t.long().clamp_max(len(frames) - 2)
    a = (t - i).float()[:, None, None]
    left, right = frames[i], frames[i + 1]
    incoming = (right - frames[(i - 1).clamp_min(0)]) * 0.5
    incoming = torch.where((i == 0)[:, None, None], right - left, incoming)
    outgoing = (frames[(i + 2).clamp_max(len(frames) - 1)] - left) * 0.5
    return left + a * ((1 - a).square() * incoming + a * ((3 - 2 * a) * (right - left) - (1 - a) * outgoing))


class SomaDataset:
    def __init__(self, config, seed, physics):
        if physics.gravity_axis != 1:
            raise ValueError("SOMA uses Y up")
        self.root = Path(config.soma_root)
        path = self.root / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run uv run nedo_training/prepare_data.py first.")
        manifest = json.loads(path.read_text())
        if manifest["format"] != "soma-v3" or manifest["source"]["fps"] != 30:
            raise ValueError("Expected a 30 Hz SOMA v3 training set")
        self.designs = {}
        self.names = []
        for design in manifest["designs"]:
            if "file" in design:
                self.designs.setdefault(design["body"], []).append(design)
                self.names.append(design["file"])
        clips = manifest["clips"]
        required = {"faces.npy", *self.names, *(c["file"] for c in clips)}
        for name in sorted(required):
            if (
                Path(name).name != name
                or hashlib.sha256((self.root / name).read_bytes()).hexdigest() != manifest["files"][name]
            ):
                raise ValueError(f"Corrupt SOMA asset {name}")
        self.faces = torch.from_numpy(np.load(self.root / "faces.npy")).long()
        order = torch.randperm(len(clips), generator=torch.Generator().manual_seed(seed)).tolist()
        cut, end = int(0.8 * len(order)), int(0.9 * len(order))
        selected = {"all": order, "train": order[:cut], "validation": order[cut:end], "test": order[end:]}[config.split]
        self.clips = [clips[i] for i in selected]
        if not self.clips or any(c["body"] not in self.designs for c in self.clips):
            raise ValueError("Empty split or missing certified garment")
        self.queue = []

    def __len__(self):
        return len(self.clips)

    def sample(self, generator, *, steps, dt):
        if not self.queue:
            self.queue = torch.randperm(len(self), generator=generator).tolist()
        clip = self.clips[self.queue.pop()]
        choices = self.designs[clip["body"]]
        design = choices[int(torch.randint(len(choices), (), generator=generator))]
        with np.load(self.root / design["file"]) as raw:
            rest, faces, pinned, anchors = (torch.from_numpy(raw[k]) for k in ("rest", "faces", "pinned", "anchors"))
        frames = np.load(self.root / clip["file"], mmap_mode="c")
        body = interpolate(torch.from_numpy(frames[: math.ceil(30 * dt * steps) + 2]), steps, dt)
        pins = None
        if len(anchors):
            pins = rest[pinned] + (body[:, anchors] - body[0, anchors])
        metadata = {
            "garment": design["file"],
            "design": design["label"],
            "category": design["family"],
            "motion": clip["file"],
            "soma_body": clip["body"],
            "start_frame": clip["start"],
        }
        return Sequence(
            design["file"] + "--" + clip["file"],
            "soma_v3",
            rest,
            faces,
            rest.clone(),
            torch.zeros_like(rest),
            body,
            self.faces,
            pinned,
            pins,
            dt,
            dt,
            steps,
            metadata,
        )
