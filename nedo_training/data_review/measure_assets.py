"""Measure the on-disk assets that the shipped deformable weight trained on.

CPU only. Writes ``site/data/assets.json``: the garment templates, the motion caches,
the split that ``data.split`` would make, the config check against the training run,
and the other assets in the datasets folder that the training does not read.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from common import CONFIG, DATASETS, RUN, load_training_config, summary, write_json
from leco._src.data._smpl import body_vertices
from leco._src.geometry.topology import mesh_topology

NODE_TYPES = {0: "free", 3: "pinned (follows the body skeleton)"}


def sha256(path, limit=None):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def garment_stats(name, source, path):
    asset = torch.load(path, weights_only=True, map_location="cpu")
    rest, faces = asset["rest_pos"].double(), asset["faces"]
    edges, face_pairs, _ = mesh_topology(faces)
    lengths = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1).numpy()
    triangles = rest[faces]
    area = 0.5 * torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]).norm(dim=-1)
    n = len(rest)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0].numpy(), edges[:, 1].numpy())), shape=(n, n))
    components, _ = connected_components(graph, directed=False)
    node_type = asset["node_type"].flatten()
    types = {int(k): int(v) for k, v in zip(*np.unique(node_type.numpy(), return_counts=True))}
    extent = (rest.max(0).values - rest.min(0).values).tolist()
    # The skinned template: the garment vertices in the mean body pose (lbs["v"]).
    skinned = asset["lbs"]["v"].double()
    skinned_lengths = (skinned[edges[:, 1]] - skinned[edges[:, 0]]).norm(dim=-1).numpy()
    return {
        "name": name, "source": source, "file": str(path), "gender": asset["gender"],
        "vertices": n, "faces": len(faces), "edges": len(edges), "hinges": len(face_pairs),
        "boundary_edges": int(len(edges) - len(face_pairs)),
        "components": int(components),
        "node_types": types, "pinned": int((node_type == 3).sum()),
        "area_m2": float(area.sum()),
        "edge_length_m": summary(lengths, (0, 5, 50, 95, 100)),
        "extent_m": extent,
        # Edge length of the skinning template over the rest edge length: the stretch that the
        # start state has before any body shape or pose is applied.
        "template_edge_ratio": summary(skinned_lengths / lengths, (0, 1, 50, 99, 100)),
    }


def motion_stats(config):
    root = Path(config.data.motion_root)
    paths = sorted(root.glob("*.npz"))
    rows = []
    for path in paths:
        with np.load(path, allow_pickle=False) as raw:
            pose, translation, dt = raw["pose"], raw["translation"], float(raw["timestep"])
        frames = len(pose)
        body, _ = body_vertices(Path(config.data.smpl_model), pose, np.zeros((frames, 10), np.float32), translation)
        speed = (body[1:] - body[:-1]).norm(dim=-1).numpy() / dt  # [frames - 1, vertices], m/s
        root_speed = np.linalg.norm(np.diff(translation, axis=0), axis=-1) / dt
        rows.append({
            "name": path.stem, "key": path.stem.split("_", 2)[-1], "frames": frames,
            "duration_s": (frames - 1) * dt,
            "body_speed_mps": {"mean": float(speed.mean()), "p50": float(np.percentile(speed, 50)),
                               "p99": float(np.percentile(speed, 99)), "max": float(speed.max())},
            "root_speed_mps": {"mean": float(root_speed.mean()), "max": float(root_speed.max())},
            "height_range_m": [float(body[..., 1].min()), float(body[..., 1].max())],
        })
    return rows


def split_table(config, names):
    """The split of ``GarmentDataset`` for each value of ``data.split``."""
    generator = torch.Generator().manual_seed(config.seed)
    keys = sorted(set(names))
    keys = [keys[i] for i in torch.randperm(len(keys), generator=generator).tolist()]
    cut = int(.8 * len(keys))
    middle = cut + (len(keys) - cut) // 2
    return {"train": keys[:cut], "validation": keys[cut:middle], "test": keys[middle:]}


def config_check(port_config):
    """Compare the config stored in the weight of the run with the config of this repository."""
    if RUN is None or not (RUN / "weights_500000.pt").exists():
        return {"status": "missing", "path": "set NEDO_RUN to the folder of the training run"}
    weights = RUN / "weights_500000.pt"
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    old, new = saved["config"], port_config.to_dict()
    differences = []
    for section in sorted(set(old) | set(new)):
        a, b = old.get(section), new.get(section)
        if not isinstance(a, dict) or not isinstance(b, dict):
            if a != b:
                differences.append({"key": section, "run": a, "repository": b})
            continue
        for key in sorted(set(a) | set(b)):
            if a.get(key, "<absent>") != b.get(key, "<absent>"):
                differences.append({"key": f"{section}.{key}", "run": a.get(key, "<absent>"),
                                    "repository": b.get(key, "<absent>")})
    log = [json.loads(line) for line in (RUN / "train.jsonl").read_text().splitlines()]
    return {"status": "read", "path": str(weights), "step": saved["step"], "contact_scale": saved["contact_scale"],
            "differences": differences,
            "log": {"records": len(log), "last": log[-1],
                    "resets_at": {str(r["step"]): r["resets"] for r in log if r["step"] % 50000 == 0 or r["step"] == 1},
                    "seconds": log[-1]["seconds"]}}


def weight_check():
    """The packaged weight against the weight of the run, tensor by tensor."""
    packaged = TRAINING_WEIGHT
    run = None if RUN is None else RUN / "weights_500000.pt"
    result = {"packaged": str(packaged), "run": str(run)}
    if run is None or not (packaged.exists() and run.exists()):
        result["status"] = "missing"
        return result
    a = torch.load(packaged, map_location="cpu", weights_only=False)
    b = torch.load(run, map_location="cpu", weights_only=True)["network"]
    state = a["state"] if "state" in a else a
    result["manifest"] = {k: v for k, v in a.get("manifest", {}).items() if k != "state"}
    same_shape = sorted(k for k in state if k in b and state[k].shape == b[k].shape)
    result["packaged_tensors"], result["run_tensors"] = len(state), len(b)
    result["tensors_with_equal_values"] = sum(bool(torch.equal(state[k], b[k])) for k in same_shape)
    result["tensors_with_same_name_and_shape"] = len(same_shape)
    # The packaged file may rename tensors; compare the sorted value fingerprints as well.
    def prints(values):
        return sorted((tuple(v.shape), round(float(v.double().sum()), 6), round(float(v.double().abs().sum()), 6))
                      for v in values.values() if torch.is_tensor(v))
    result["fingerprints_equal"] = prints(state) == prints(b)
    result["status"] = "read"
    return result


TRAINING_WEIGHT = CONFIG.parents[2] / "newton_neural/_src/nedo/weights/nedo_deformable.pt"


def other_assets():
    """What else is in the datasets folder. The training of the shipped weight reads none of it."""
    vto = DATASETS / "vto-dataset"
    result = {
        "vto_dress_simulations": len(list((vto / "dress/simulations").glob("*.pkl"))),
        "vto_dress_by_shape": {},
        "vto_tshirt_simulations": len(list((vto / "tshirt/simulations").glob("*.pkl"))),
        "hood_garment_dict": [], "ccraft_smpl_dicts": [], "ccraft_smplx_dicts": [],
        "tet_meshes": sorted(p.stem for p in (DATASETS / "gaia-tet-meshes").glob("*.npz")),
        "validation_cases": [],
    }
    for path in (vto / "dress/simulations").glob("*.pkl"):
        shape = path.stem.split("_")[1]
        result["vto_dress_by_shape"][shape] = result["vto_dress_by_shape"].get(shape, 0) + 1
    import pickle
    with (DATASETS / "hood_data/aux_data/garments_dict.pkl").open("rb") as handle:
        result["hood_garment_dict"] = sorted(pickle.load(handle))
    for kind in ("smpl", "smplx"):
        folder = DATASETS / "ccraft_data/aux_data/garment_dicts" / kind
        result[f"ccraft_{kind}_dicts"] = sorted(p.stem for p in folder.glob("*.pkl"))
    for case in sorted((DATASETS / "examples-data").iterdir()):
        if not (case / "garment/geometry.npz").exists():
            continue
        with np.load(case / "garment/geometry.npz") as g:
            stitches = int(g["stitch_indices"].shape[0]) if "stitch_indices" in g else 0
            entry = {"name": case.name, "vertices": int(g["rest"].shape[0]), "triangles": int(g["triangles"].shape[0]),
                     "panels": int(len(np.unique(g["component_id"]))), "stitches": stitches,
                     "component_names": [str(x) for x in g["component_names"].tolist()][:12]}
        times = np.load(case / "body_sequence/timestamps.npy")
        entry["body_frames"], entry["duration_s"] = int(len(times)), float(times[-1] - times[0])
        entry["has_reference"] = (case / "reference/cloth.npy").exists()
        with np.load(case / "garment/attachments.npz") as a:
            entry["attachments"] = int(len(a["cloth_vertex_ids"]))
        result["validation_cases"].append(entry)
    return result


def main():
    config, port_config = load_training_config()
    data = config.data
    garments = [garment_stats(name, "HOOD", Path(data.hood_root) / "leco_garments" / f"{name}.pt")
                for name in data.garments]
    garments += [garment_stats("ccraft/" + name, "ContourCraft", Path(data.ccraft_root) / "leco_garments" / f"{name}.pt")
                 for name in data.ccraft_garments]
    motions = motion_stats(config)
    manifest = json.loads((Path(data.motion_root) / "manifest.json").read_text())
    payload = {
        "config_file": str(CONFIG.relative_to(CONFIG.parents[2])),
        "config": port_config.to_dict(),
        "config_paths_as_written": {k: getattr(port_config.data, k) for k in
                                    ("vto_root", "hood_root", "ccraft_root", "motion_root", "smpl_model")},
        "config_paths_exist": {k: Path(getattr(port_config.data, k)).exists() for k in
                               ("vto_root", "hood_root", "ccraft_root", "motion_root", "smpl_model")},
        "datasets_root": str(DATASETS),
        "garments": garments,
        "motions": motions,
        "motion_manifest": manifest,
        "split": split_table(config, [m["key"] for m in motions]),
        "split_used": data.split,
        "config_check": config_check(port_config),
        "weight_check": weight_check(),
        "other_assets": other_assets(),
    }
    payload["totals"] = {
        "garments": len(garments),
        "motions": len(motions),
        "motion_frames": sum(m["frames"] for m in motions),
        "motion_seconds": sum(m["duration_s"] for m in motions),
        "garment_vertices": [min(g["vertices"] for g in garments), max(g["vertices"] for g in garments)],
    }
    write_json("assets.json", payload)


if __name__ == "__main__":
    main()
