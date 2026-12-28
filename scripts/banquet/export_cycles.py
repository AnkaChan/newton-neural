"""Bake G1 forward kinematics and reconstruct SPH surfaces for Blender's bundled Python."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from arm import BASE, geometry, humanoid
from preview import surface
from scipy.sparse import coo_matrix

OUT = Path("data/banquet/noel")


def liquid(job):
    name, i, particles = job
    path = OUT / name / f"liquid-{i:03}.npz"
    vertices, faces, normals = surface(particles)
    # Weld the marching-cubes tiles before smoothing. Use the outward gradient for orientation.
    _, ids, inverse = np.unique(np.round(vertices, 6), axis=0, return_index=True, return_inverse=True)
    v = vertices[ids]
    f = inverse.reshape(-1)[faces]
    a, b, c = v[f].transpose(1, 0, 2)
    if np.sum(np.cross(b - a, c - a) * normals[ids[f[:, 0]]]) < 0:
        f = f[:, ::-1]
    row = f.ravel()
    adj = coo_matrix((np.ones(len(row)), (row, np.roll(f, 1, axis=1).ravel())), shape=(len(v), len(v))).tocsr()
    denom = np.maximum(adj.sum(axis=1).A, 1)
    for _ in range(3):
        v = 0.45 * v + 0.55 * (adj @ v) / denom
    np.savez(path, v=v.astype("f"), f=f.astype("i"))


def bake(name, workers):
    import mujoco as mj

    src = np.load(OUT.parent / "fingers" / (name + ".npz"))
    model = humanoid()
    d = mj.MjData(model)
    geoms = np.flatnonzero(model.geom_group == 2)
    meshes = {}
    for i, g in enumerate(geoms):
        v, f = geometry(model, g)
        meshes[f"v{i}"] = v
        meshes[f"f{i}"] = f
    labels = [model.mesh(model.geom_dataid[g]).name for g in geoms]
    transforms = []
    for q in src["q"]:
        d.qpos[:] = q
        mj.mj_forward(model, d)
        pos = np.vstack([d.geom_xpos[geoms], d.body("torso_link").xpos]) + BASE
        rot = np.vstack([d.geom_xmat[geoms], d.body("torso_link").xmat]).reshape(-1, 3, 3)
        transforms.append(np.concatenate([rot, pos[:, :, None]], axis=2))
    (OUT / name).mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "g1.npz", labels=labels, material=model.geom_matid[geoms], **meshes)
    np.savez(OUT / name / "poses.npz", robot=transforms, **{k: src[k] for k in ("cloth", "triangles", "hands", "cups")})
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(liquid, ((name, i, w) for i, w in enumerate(src["water"]))))
    print(f"{name} exported {len(transforms)} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("take", choices=["pull", "spill"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    bake(args.take, args.workers)
