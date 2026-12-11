from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle
from zipfile import ZipFile

import numpy as np
import torch


_pose_workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="body-pose")


class _ChumpyArray:
    """Read the stored numeric array without importing Chumpy."""

    def __setstate__(self, state):
        self.__dict__.update(state)


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("chumpy.ch", "Ch"):
            return _ChumpyArray
        if (module, name) == ("scipy.sparse.csc", "csc_matrix"):
            from scipy.sparse import csc_matrix
            return csc_matrix
        return super().find_class(module, name)


@lru_cache(maxsize=4)
def _model(path: Path, gender="female") -> dict[str, torch.Tensor]:
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            suffix = {"female": "f", "male": "m"}[gender]
            name = next(n for n in archive.namelist() if n.endswith(f"basicmodel_{suffix}_lbs_10_207_0_v1.1.0.pkl"))
            with archive.open(name) as handle:
                raw = _ModelUnpickler(handle, encoding="latin1").load()
    else:
        with path.open("rb") as handle:
            raw = _ModelUnpickler(handle, encoding="latin1").load()
    shape = raw["shapedirs"]
    if isinstance(shape, _ChumpyArray):
        shape = shape.x
    parents = torch.tensor(np.asarray(raw["kintree_table"])[0].astype(np.int64))
    parents[0] = -1
    return {
        "v_template": torch.tensor(np.asarray(raw["v_template"]), dtype=torch.float32),
        "shapedirs": torch.tensor(np.asarray(shape)[:, :, :10], dtype=torch.float32),
        "posedirs": torch.tensor(np.asarray(raw["posedirs"]).reshape(-1, 207).T.copy(), dtype=torch.float32),
        "J_regressor": torch.tensor(raw["J_regressor"].toarray(), dtype=torch.float32),
        "parents": parents,
        "lbs_weights": torch.tensor(np.asarray(raw["weights"]), dtype=torch.float32),
        "faces": torch.tensor(np.asarray(raw["f"]).astype(np.int64)),
    }


@torch.no_grad()
def body_vertices(model_path: Path, pose: np.ndarray, shape: np.ndarray,
                  translation: np.ndarray, *, gender="female") -> tuple[torch.Tensor, torch.Tensor]:
    from smplx.lbs import lbs
    model = _model(model_path.resolve(), gender)
    arguments = {key: value for key, value in model.items() if key != "faces"}
    @torch.no_grad()
    def pose_chunk(start):
        section = slice(start, start + 32)
        vertices, _ = lbs(torch.as_tensor(shape[section], dtype=torch.float32),
                          torch.as_tensor(pose[section], dtype=torch.float32), **arguments)
        return vertices + torch.as_tensor(translation[section], dtype=torch.float32)[:, None]

    # Independent frame chunks share the read-only body model.
    starts = range(0, len(pose), 32)
    vertices = list(_pose_workers.map(pose_chunk, starts)) if len(starts) > 1 else [pose_chunk(0)]
    return torch.cat(vertices), model["faces"]


@torch.no_grad()
def garment_vertices(model_path, garment, pose, betas, indices=None, *, gender="female"):
    """Skin the initial cloth or prescribed boundary with the body's skeleton."""
    from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes, vertices2joints

    model = _model(Path(model_path).resolve(), gender)
    joints = vertices2joints(model["J_regressor"], model["v_template"] + blend_shapes(betas, model["shapedirs"]))
    rotations = batch_rodrigues(pose.reshape(-1, 3)).reshape(len(pose), 24, 3, 3)
    _, transforms = batch_rigid_transform(rotations, joints, model["parents"], dtype=pose.dtype)
    v, shape, pose_basis, weights = (garment[k] for k in ("v", "shapedirs", "posedirs", "lbs_weights"))
    if indices is not None:
        v, shape, weights = v[indices], shape[indices], weights[indices]
        pose_basis = pose_basis.reshape(207, -1, 3)[:, indices].flatten(1)
    shaped = v + blend_shapes(betas, shape)
    offsets = (rotations[:, 1:] - torch.eye(3, dtype=pose.dtype)).reshape(len(pose), 207) @ pose_basis
    posed = shaped + offsets.reshape(len(pose), -1, 3)
    transform = (weights @ transforms.reshape(len(pose), 24, 16)).reshape(len(pose), -1, 4, 4)
    homogeneous = torch.cat((posed, torch.ones_like(posed[..., :1])), -1)
    return (transform @ homogeneous[..., None])[..., :3, 0]
