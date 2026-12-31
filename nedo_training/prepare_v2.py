"""Prepare external assets for fixed v2 validation and legacy checkpoints."""

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import torch
from leco._src.config import load_config


def save_garment(raw, target, *, ccraft=False):
    if ccraft:
        if raw.get("gender") not in {"female", "male"} or raw.get("model_type", "smpl") != "smpl":
            raise ValueError("training garments must use male or female SMPL skinning")
        if np.asarray(raw.get("button_edges", [])).size:
            raise ValueError("button constraints are not supported")
    asset = {key: torch.as_tensor(np.asarray(raw[key]).copy()) for key in ("rest_pos", "faces", "node_type")}
    asset["rest_pos"], asset["faces"] = asset["rest_pos"].float(), asset["faces"].long()
    asset["gender"] = str(raw.get("gender", "female"))
    asset["lbs"] = {
        key: torch.as_tensor(np.asarray(raw["lbs"][key]).copy()).float()
        for key in ("v", "shapedirs", "posedirs", "lbs_weights")
    }
    if ccraft:
        from leco._src.sim.builder import ModelBuilder  # noqa: PLC0415

        ModelBuilder(asset["rest_pos"], asset["faces"]).build()
        n = len(asset["rest_pos"])
        shapes = {"v": (n, 3), "shapedirs": (n, 3, 10), "posedirs": (207, 3 * n), "lbs_weights": (n, 24)}
        for key, shape in shapes.items():
            if asset["lbs"][key].shape != shape or not torch.isfinite(asset["lbs"][key]).all():
                raise ValueError(f"invalid garment skinning array: {key}")
    torch.save(asset, target)
    print(f"Prepared {target.stem}: {len(asset['rest_pos'])} vertices", flush=True)  # noqa: T201


def prepare_garments(config):
    data = config.data
    output = Path(data.hood_root) / "leco_garments"
    output.mkdir(exist_ok=True)
    with (Path(data.hood_root) / "aux_data/garments_dict.pkl").open("rb") as handle:
        garments = pickle.load(handle)
    for name in data.garments:
        save_garment(garments[name], output / f"{name}.pt")
    output = Path(data.ccraft_root) / "leco_garments"
    if data.ccraft_garments:
        output.mkdir(exist_ok=True)
    for name in data.ccraft_garments:
        source = Path(data.ccraft_root) / "aux_data/garment_dicts/smpl" / f"{name}.pkl"
        convert = not source.exists()
        if convert:
            source = Path(data.ccraft_root) / "aux_data/garment_dicts/smplx" / f"{name}.pkl"
        with source.open("rb") as handle:
            raw = pickle.load(handle, encoding="latin1")
        if convert:
            from leco._src.data.garment_transfer import transfer_smplx  # noqa: PLC0415

            raw = transfer_smplx(
                raw,
                Path(data.ccraft_root) / "aux_data/body_models/canonical_meshes",
                data.smpl_model,
                config.physics.body_contact_radius,
            )
        save_garment(raw, output / f"{name}.pt", ccraft=True)


def prepare_motions(config):
    data = config.data
    output = Path(data.motion_root)
    output.mkdir(exist_ok=True)
    paths = sorted((Path(data.vto_root) / "simulations").glob("dress_shape01_*.pkl"))
    for path in paths:
        with path.open("rb") as handle:
            raw = pickle.load(handle, encoding="latin1")
        if not math.isclose(float(raw["conf"]["frame_time"]), 1 / 30, rel_tol=1e-7):
            raise ValueError(f"{path}: expected 30 Hz source motion")
        np.savez_compressed(
            output / (path.stem + ".npz"),
            pose=np.asarray(raw["pose"], dtype=np.float32),
            translation=np.asarray(raw["translation"], dtype=np.float32),
            timestep=1 / 30,
            source_path=str(path),
        )
    (output / "manifest.json").write_text(
        json.dumps(
            {"motions": len(paths), "source": str(Path(data.vto_root)), "shape": "shape01", "timestep": 1 / 30},
            indent=2,
        )
    )
    print(f"Prepared {len(paths)} motion-only sequences", flush=True)  # noqa: T201


def prepare(config):
    prepare_garments(config)
    prepare_motions(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs" / "deformable_v2.yaml")
    prepare(load_config(parser.parse_args().config))
