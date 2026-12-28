"""Independently test the rendered G1 meshes against cloth triangles using FCL."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import fcl
import numpy as np
from arm import BASE, MESHES, geometry, hand_geoms, humanoid
from check_cloth import ROOT
from scipy.spatial.transform import Rotation


def mesh(vertices, faces):
    shape = fcl.BVHModel()
    shape.beginModel(len(faces), len(vertices))
    shape.addSubModel(vertices, faces)
    shape.endModel()
    return fcl.CollisionObject(shape)


@lru_cache(maxsize=1)
def hands():
    model = humanoid()
    return [mesh(*geometry(model, i)) for i in hand_geoms(model)]


def crossings(batch):
    positions, triangles, transforms = batch
    request = fcl.CollisionRequest()
    result = np.zeros((len(positions), len(hands())), dtype=bool)
    for k, (v, t) in enumerate(zip(positions, transforms, strict=True)):
        cloth = mesh(v, triangles)
        rot = Rotation.from_quat(t[:, 3:]).as_matrix()
        for j, part in enumerate(hands()):
            part.setTransform(fcl.Transform(rot[j], t[j, :3]))
            result[k, j] = fcl.collide(part, cloth, request, fcl.CollisionResult()) > 0
    return result


def check_render_poses(q, poses):
    """Match saved collision geometry to the MuJoCo FK used by the renderer."""
    import mujoco as mj

    model = humanoid()
    data = mj.MjData(model)
    ids = hand_geoms(model)
    for joints, h in zip(q, poses, strict=True):
        data.qpos[:] = joints
        mj.mj_forward(model, data)
        if not (
            np.allclose(data.geom_xpos[ids] + BASE, h[:, :3], rtol=0.0, atol=1.0e-7)
            and np.allclose(
                data.geom_xmat[ids].reshape(-1, 3, 3), Rotation.from_quat(h[:, 3:]).as_matrix(), rtol=0.0, atol=1.0e-7
            )
        ):
            raise ValueError("Hand geometry does not match rendered joint state")


def inspect_hands(name, trace=False, workers=6):
    with np.load(ROOT / f"{name}.npz") as data:
        tri = data["triangles"]
        poses = data["hands"]
        check_render_poses(data["q"], poses)
        frames = data["cloth"].reshape(len(poses), -1, 3)
        if trace:
            samples = np.load(ROOT / f"{name}-trace.npy", mmap_mode="r")
            links = np.load(ROOT / f"{name}-hands.npy", mmap_mode="r")
            if (
                len(samples) != len(data["contact"])
                or not np.array_equal(samples[1::36], frames)
                or not np.allclose(links[1::36], poses)
            ):
                raise ValueError(f"{name} has a missing or stale substep trace")
        else:
            samples = frames
            links = poses
    if not np.isfinite(samples).all() or not np.isfinite(links).all():
        raise ValueError("Invalid mesh transform or particle position")
    batches = ((samples[i : i + 24], tri, links[i : i + 24]) for i in range(0, len(samples), 24))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = np.concatenate(list(pool.map(crossings, batches)))
    bad = np.flatnonzero(result.any(1))
    print(f"{name}  {len(bad)} / {len(samples)} samples with cloth-hand crossings")
    for j in np.flatnonzero(result.any(0)):
        ids = np.flatnonzero(result[:, j])
        print("left" if j < len(MESHES) else "right", MESHES[j % len(MESHES)], len(ids), ids[:8], ids[-1])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    checks = [inspect_hands(name, args.trace, args.workers) for name in args.names]
    if any(check.any() for check in checks):
        raise SystemExit(1)
