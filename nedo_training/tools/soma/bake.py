"""Bake SOMA-X surfaces from the generated MotionBricks set, without a cloth checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.pilot.resolve() / "scripts"))
    import bake_bodies as bake  # noqa: PLC0415

    bake.DEVICE = args.device
    source = args.pilot / "out/soma_set_v2"
    skeleton = dict(np.load(source / "skeleton.npz"))
    names = list(skeleton["names"])
    pelvis = Rotation.from_quat(skeleton["reference_local_transforms"][0, 3:])
    bodies = json.loads((source / "bodies.json").read_text())
    clips = json.loads((source / "clips.json").read_text())
    layer = bake.make_layer(args.pilot / "soma-assets")
    np.save(args.output / "faces.npy", layer.faces.cpu().numpy().astype(np.int32))
    fingers = bake.fist_rotations(skeleton)
    for i, record in enumerate(clips):
        clip = record["clip"]
        body = bodies[i % len(bodies)]
        path = args.output / f"{clip}.npz"
        if path.exists():
            continue
        with np.load(source / "clips" / f"{clip}.npz") as data:
            assert float(data["fps"]) == 30
            transforms = data["local_transforms"].astype(np.float64)
        # Keep the last still frame. Each clip starts with 13 identical poses.
        start = 12
        np.testing.assert_allclose(transforms[0], transforms[start], atol=1e-7)
        local = transforms[start : start + 27].copy()
        for joint, quat in fingers.items():
            local[:, joint, 3:] = quat
        for side, sign in (("Left", 1), ("Right", -1)):
            spread = Rotation.from_euler("z", sign * body["leg_abduction_deg"], degrees=True)
            j = names.index(side + "Leg")
            local[:, j, 3:] = (pelvis.inv() * spread * pelvis * Rotation.from_quat(local[:, j, 3:])).as_quat()
        verts, _ = bake.pose_body(layer, body["phenotype"], local, body["scale"])
        verts[:, :, 1] -= verts[0, :, 1].min()
        if not np.isfinite(verts).all() or len(verts) != 27:
            raise ValueError(clip)
        np.savez(path, body=body["body"], start=start, frames=verts.astype(np.float32))
        print(clip, body["body"], flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
