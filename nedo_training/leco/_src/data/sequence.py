from dataclasses import dataclass, field
import math
from pathlib import Path

import torch


def subdivision(source_dt: float, dt: float) -> int:
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(source_dt) or source_dt <= 0:
        raise ValueError("timesteps must be finite and positive")
    ratio = source_dt / dt
    factor = round(ratio)
    if factor < 1 or not math.isclose(ratio, factor, rel_tol=1e-7):
        raise ValueError("dt must be an integer subdivision of the source timestep")
    return factor


@dataclass(frozen=True)
class Sequence:
    """CPU geometry for one episode; source motion is interpolated on demand.

    ``pin_frames`` contains only prescribed boundary vertices, in ``pin_mask``
    order. Free cloth positions exist only in the initial state.

    ``tets`` [T, 4] are tetrahedra in the same vertex array as the cloth triangles ``faces``; ``faces``
    may be empty then. ``objects`` [N] gives the deformable object of each vertex (see ModelBuilder).
    ``metadata["tet_material"]`` holds the fields of the TetMaterial, or a list with one per tet body.
    """

    name: str
    source: str
    rest: torch.Tensor
    faces: torch.Tensor
    initial_positions: torch.Tensor
    initial_velocity: torch.Tensor
    body_frames: torch.Tensor
    body_faces: torch.Tensor
    pin_mask: torch.Tensor
    pin_frames: torch.Tensor | None
    dt: float
    source_dt: float
    num_steps: int
    metadata: dict = field(default_factory=dict)
    tets: torch.Tensor | None = None
    objects: torch.Tensor | None = None

    def __post_init__(self):
        factor = subdivision(self.source_dt, self.dt)
        if self.num_steps < 1 or self.num_steps > (len(self.body_frames) - 1) * factor:
            raise ValueError("episode steps exceed the prescribed body motion")
        if self.initial_positions.shape != self.rest.shape or self.initial_velocity.shape != self.rest.shape:
            raise ValueError("initial positions and velocity must match the rest mesh")
        if self.pin_mask.shape != (len(self.rest),) or self.pin_mask.dtype != torch.bool:
            raise ValueError("pin_mask must be a boolean value per cloth vertex")
        if self.pin_frames is None:
            if self.pin_mask.any():
                raise ValueError("pinned vertices need prescribed targets")
        elif self.pin_frames.shape != (len(self.body_frames), int(self.pin_mask.sum()), 3):
            raise ValueError("pin_frames must match the body timeline and pinned vertex count")
        if self.tets is not None and (self.tets.ndim != 2 or self.tets.shape[1] != 4):
            raise ValueError("tets must contain tetrahedra [T, 4]")
        if self.objects is not None and self.objects.shape != (len(self.rest),):
            raise ValueError("objects must give one object per vertex")

    def _at(self, frames: torch.Tensor, step: int) -> torch.Tensor:
        if not 0 <= step <= self.num_steps:
            raise IndexError(f"step {step} outside [0, {self.num_steps}]")
        index, offset = divmod(step, subdivision(self.source_dt, self.dt))
        if offset == 0:
            return frames[index]
        return torch.lerp(frames[index], frames[index + 1], offset * self.dt / self.source_dt)

    def body_at(self, step: int) -> torch.Tensor:
        return self._at(self.body_frames, step)

    def pins_at(self, step: int) -> torch.Tensor | None:
        return None if self.pin_frames is None else self._at(self.pin_frames, step)


def sequence_paths(vto_root: str | Path, cloth_transformer_root: str | Path | None = None,
                   *, seed: int = 317, split: str = "all") -> tuple[Path, ...]:
    """List inference sequences with deterministic, disjoint motion splits."""
    groups = [sorted(Path(vto_root).glob("simulations/*.pkl"))]
    if cloth_transformer_root is not None:
        groups.append(sorted(Path(cloth_transformer_root).glob("*.npz")))
    if split not in {"all", "train", "validation", "test"}:
        raise ValueError("split must be all, train, validation, or test")
    result = []
    for source_index, paths in enumerate(groups):
        generator = torch.Generator().manual_seed(seed + source_index)
        if not paths:
            raise FileNotFoundError("a configured dataset contains no sequences")
        # Split by motion to prevent leakage between body-shape variants.
        keys = sorted({p.stem.split("_", 2)[-1] if p.suffix == ".pkl" else p.stem for p in paths})
        keys = [keys[i] for i in torch.randperm(len(keys), generator=generator).tolist()]
        cut = int(len(keys) * 0.8)
        middle = cut + (len(keys) - cut) // 2
        selected = {"all": keys, "train": keys[:cut], "validation": keys[cut:middle], "test": keys[middle:]}[split]
        paths = [p for p in paths if (p.stem.split("_", 2)[-1] if p.suffix == ".pkl" else p.stem) in selected]
        if not paths:
            raise ValueError(f"{split} split is empty")
        result.extend(paths[i] for i in torch.randperm(len(paths), generator=generator).tolist())
    return tuple(result)
