"""Publish a self-contained training directory only after checking every clip and garment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("baked", type=Path)
    parser.add_argument("wardrobe", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    source = args.pilot / "out/soma_set_v2"
    source_info = json.loads((source / "manifest.json").read_text())
    designs = json.loads((args.wardrobe / "wardrobe.json").read_text())
    files = {}
    for design in designs:
        if "file" in design:
            name = design["file"]
            data = args.wardrobe / name
            if sha(data) != design["sha256"]:
                raise ValueError(name)
            (root / name).write_bytes(data.read_bytes())
            files[name] = sha(root / name)
    faces = np.load(args.baked / "faces.npy")
    np.testing.assert_array_equal(faces, np.load(source / "body_rig.npz")["faces"])
    np.save(root / "faces.npy", faces)
    files["faces.npy"] = sha(root / "faces.npy")
    initial = {}
    clips = []
    for path in sorted(args.baked.glob("clip_*.npz")):
        with np.load(path) as data:
            body, frames, start = str(data["body"]), data["frames"], int(data["start"])
        if not any(d["body"] == body and "file" in d for d in designs):
            raise ValueError(f"No approved garment for {body}")
        if frames.shape != (27, faces.max() + 1, 3) or not np.isfinite(frames).all():
            raise ValueError(path)
        # Reuse a fitted design only when its initial body is identical.
        np.testing.assert_array_equal(initial.setdefault(body, frames[0].copy()), frames[0])
        speed = float(np.linalg.norm(np.diff(frames, axis=0), axis=2).max() * 30)
        name = path.stem + ".npy"
        np.save(root / name, frames)
        files[name] = sha(root / name)
        clips.append(
            {
                "file": name,
                "body": body,
                "start": start,
                "max_speed": speed,
                "source_sha256": sha(source / "clips" / path.name),
            }
        )
    if len(clips) != source_info["clips"] or len(initial) != len(json.loads((source / "bodies.json").read_text())):
        raise ValueError("Incomplete bake")
    inputs = [source / name for name in ("bodies.json", "body_rig.npz", "skeleton.npz", "manifest.json")]
    inputs.extend(
        args.pilot / "scripts" / name
        for name in ("bake_bodies.py", "soma_utils.py", "procedural_garments.py", "build_scene.py")
    )
    manifest = {
        "format": "soma-v3",
        "source": source_info,
        "inputs": {path.name: sha(path) for path in inputs},
        "clips": clips,
        "designs": designs,
        "files": files,
    }
    tmp = root / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False))
    tmp.replace(root / "manifest.json")


if __name__ == "__main__":
    main()
