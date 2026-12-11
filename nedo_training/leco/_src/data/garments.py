"""Sample garment templates, body shapes, and motion-only sequences."""

from pathlib import Path
import math

import numpy as np
import torch

from ._smpl import body_vertices, garment_vertices
from .motion import resample
from .sequence import Sequence, subdivision


class GarmentDataset:
    def __init__(self, config, seed):
        self.config = config
        self.garments = {name: torch.load(Path(config.hood_root) / "leco_garments" / f"{name}.pt",
                                         weights_only=True, map_location="cpu") for name in config.garments}
        self.garments.update({"ccraft/" + name: torch.load(Path(config.ccraft_root) / "leco_garments" / f"{name}.pt",
                                                         weights_only=True, map_location="cpu")
                              for name in config.ccraft_garments})
        self.names = list(self.garments)
        paths = sorted(Path(config.motion_root).glob("*.npz"))
        if not paths:
            raise FileNotFoundError("motion cache is empty; run prepare_data.py first")
        generator = torch.Generator().manual_seed(seed)
        names = sorted({p.stem.split("_", 2)[-1] for p in paths})
        names = [names[i] for i in torch.randperm(len(names), generator=generator).tolist()]
        cut = int(.8 * len(names))
        middle = cut + (len(names) - cut) // 2
        selected = {"all": names, "train": names[:cut], "validation": names[cut:middle], "test": names[middle:]}[config.split]
        self.paths = [p for p in paths if p.stem.split("_", 2)[-1] in selected]
        if not self.paths:
            raise ValueError("selected motion split is empty")
        self.motions = []
        for path in self.paths:
            with np.load(path, allow_pickle=False) as raw:
                source_dt = float(raw["timestep"])
                if not math.isclose(source_dt, 1 / 30, rel_tol=1e-7):
                    raise ValueError("motion cache must contain original 30 Hz poses; run prepare_data.py")
                self.motions.append((torch.from_numpy(raw["pose"].copy()), torch.from_numpy(raw["translation"].copy())))
        self.queue = []

    def __len__(self):
        return len(self.paths)

    def sample(self, generator, *, steps, dt):
        if not self.queue:
            self.queue = torch.randperm(len(self.paths), generator=generator).tolist()
        index = self.queue.pop()
        name = self.names[int(torch.randint(len(self.garments), (), generator=generator))]
        low, high = self.config.body_shape_range
        betas = low + (high - low) * torch.rand((1, 10), generator=generator)
        pose, translation = self.motions[index]
        factor = subdivision(1 / 30, dt)
        steps = min(steps, (len(pose) - 1) * factor)
        intervals = math.ceil(steps / factor)
        maximum = len(pose) - 1 - intervals
        origin = float(torch.rand((), generator=generator)) < self.config.origin_start_probability
        start = 0 if origin or maximum == 0 else 1 + int(torch.randint(maximum, (), generator=generator))
        section = slice(start, start + intervals + 1)
        pose, translation = resample(pose[section], translation[section], factor)
        pose, translation = pose[:steps + 1], translation[:steps + 1]
        shape = betas.expand(len(pose), -1)
        garment = self.garments[name]
        gender = garment["gender"]
        body, body_faces = body_vertices(Path(self.config.smpl_model), pose, shape, translation, gender=gender)
        initial = garment_vertices(self.config.smpl_model, garment["lbs"], pose[:1], shape[:1], gender=gender)[0] + translation[0]
        pinned = garment["node_type"].flatten() == 3
        pins = None
        if pinned.any():
            indices = pinned.nonzero().flatten()
            pins = garment_vertices(self.config.smpl_model, garment["lbs"], pose, shape, indices, gender=gender) + translation[:, None]
            pins[0] = initial[pinned]
        return Sequence(name.replace("/", "--") + "--" + self.paths[index].stem, "garment_vto", garment["rest_pos"], garment["faces"],
                        initial, torch.zeros_like(initial), body, body_faces, pinned, pins, dt, dt, steps,
                        {"garment": name, "body_gender": gender, "motion": str(self.paths[index]), "start_frame": start,
                         "body_betas": betas[0].tolist()})
