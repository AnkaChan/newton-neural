from functools import lru_cache
import math
import json
import os
import tempfile
from pathlib import Path
import pickle

import numpy as np
import torch

from .motion import resample
from .sequence import Sequence, subdivision


def read_obj(path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    vertices, faces = [], []
    with Path(path).open() as handle:
        for line in handle:
            words = line.split()
            if not words:
                continue
            if words[0] == "v":
                vertices.append([float(v) for v in words[1:4]])
            elif words[0] == "f":
                if len(words) != 4:
                    raise ValueError(f"{path}: only triangle meshes are supported")
                faces.append([int(v.split("/")[0]) - 1 for v in words[1:]])
    return torch.tensor(vertices, dtype=torch.float32), torch.tensor(faces, dtype=torch.long)


@lru_cache(maxsize=2)
def _read(path: Path) -> dict:
    if path.suffix == ".pkl":
        with path.open("rb") as handle:
            return pickle.load(handle, encoding="latin1")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in ("initial", "traj", "traj_vel", "triangles",
                                             "collision_vertices", "collision_triangles")}


@lru_cache(maxsize=1)
def _vto_rest(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    return read_obj(path)


def _float(value) -> torch.Tensor:
    return torch.from_numpy(np.asarray(value, dtype=np.float32).copy())


def _faces(value) -> torch.Tensor:
    value = np.asarray(value)
    # VTO stores integral face indices as float32; reject lossy conversions.
    if not np.issubdtype(value.dtype, np.integer) and (
            not np.issubdtype(value.dtype, np.floating)
            or not np.isfinite(value).all() or not np.equal(value, np.floor(value)).all()):
        raise ValueError("face indices must have finite integer values")
    return torch.from_numpy(value.astype(np.int64, copy=True))


def load_sequence(path: str | Path, *, smpl_model: str | Path | None = None,
                  start_frame: int = 0, steps: int | None = None,
                  dt: float = 1 / 300) -> Sequence:
    """Select one initial cloth state and retain only prescribed future motion.

    VTO poses are resampled before SMPL evaluation; CT body meshes are
    interpolated on demand. CT velocities are displacements per source frame.
    Neither dataset supplies animation pin labels, so all cloth vertices remain free.
    """
    path = Path(path).resolve()
    if path.suffix not in {".pkl", ".npz"}:
        raise ValueError("expected a VTO .pkl or ClothTransformer .npz sequence")
    raw = _read(path)
    vto = path.suffix == ".pkl"
    trajectory = raw["vertices" if vto else "traj"]
    source_dt = float(raw["conf"]["frame_time"]) if vto else 1 / 60
    factor = subdivision(source_dt, dt)
    total_frames = len(trajectory)
    if total_frames < 2:
        raise ValueError(f"{path}: sequence needs at least two frames")
    if steps is not None and steps < 1:
        raise ValueError("steps must be positive")
    if not 0 <= start_frame < total_frames - 1:
        raise ValueError("start_frame must leave at least one source interval")
    if steps is None:
        steps = (total_frames - 1 - start_frame) * factor
    last = start_frame + math.ceil(steps / factor)
    if last >= total_frames:
        raise ValueError("requested steps exceed the sequence duration")
    section = slice(start_frame, last + 1)
    initial = _float(trajectory[start_frame])
    if vto:
        from ._smpl import body_vertices
        if smpl_model is None:
            raise ValueError("VTO requires the official female SMPL model")
        template = path.parent.parent / f"{path.stem.split('_', 1)[0]}.obj"
        rest, template_faces = _vto_rest(template)
        faces = _faces(raw["faces"])
        if rest.shape != initial.shape or not torch.equal(faces, template_faces):
            raise ValueError(f"{path}: cloth topology differs from {template.name}")
        velocity = (initial - _float(trajectory[start_frame - 1])) / source_dt if start_frame else torch.zeros_like(initial)
        pose, translation = resample(_float(raw["pose"][section]),
                                     _float(raw["translation"][section]), factor)
        pose, translation = pose[:steps + 1], translation[:steps + 1]
        # VTO body shape is constant within a sequence.
        shape = _float(raw["shape"][start_frame:start_frame + 1]).expand(len(pose), -1)
        body, body_faces = body_vertices(Path(smpl_model), pose, shape, translation)
    else:
        rest = _float(raw["initial"][:, :3])
        faces = _faces(raw["triangles"])
        velocity = _float(raw["traj_vel"][start_frame]) / source_dt
        body = _float(raw["collision_vertices"][section])
        body_faces = _faces(raw["collision_triangles"])
    for vertices, triangles in ((rest, faces), (body[0], body_faces)):
        if triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles):
            raise ValueError(f"{path}: expected nonempty triangular meshes")
        if triangles.min() < 0 or triangles.max() >= len(vertices):
            raise ValueError(f"{path}: face indices are out of range")
    if any(not torch.isfinite(x).all() for x in (rest, initial, velocity, body)):
        raise ValueError(f"{path}: nonfinite geometry")
    return Sequence(
        name=path.stem, source="vto" if vto else "cloth_transformer", rest=rest,
        faces=faces, initial_positions=initial, initial_velocity=velocity,
        body_frames=body, body_faces=body_faces,
        pin_mask=torch.zeros(len(rest), dtype=torch.bool), pin_frames=None,
        dt=dt, source_dt=dt if vto else source_dt, num_steps=steps,
        metadata={"path": str(path), "start_frame": start_frame, "source_total_frames": total_frames},
    )


def save_rollout(path: str | Path, positions: torch.Tensor, faces: torch.Tensor, dt: float,
                 *, body_positions=None, body_faces=None, metadata=None, energy=None) -> None:
    """Replace the output only after the full archive is written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(positions=positions.detach().cpu().numpy(), faces=faces.detach().cpu().numpy(),
                  dt=dt, metadata_json=json.dumps(metadata or {}), energy_json=json.dumps(energy or []))
    if body_positions is not None:
        arrays.update(body_positions=body_positions.detach().cpu().numpy(),
                      body_faces=body_faces.detach().cpu().numpy())
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_checkpoint(path, payload):
    """Keep the previous checkpoint intact if serialization fails."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)
