# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Export real mesh geometry, rigid transforms and synchronized measurements for the review site."""

import csv
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from record import load
from scene import TASKS, H, build, source
from scipy.spatial import ConvexHull


def geometry(out):
    """Preserve the indexed URDF visuals. Build collision views directly from the compiled model."""
    chunks = bytearray()
    meshes = {}

    def mesh(vertices, indices):
        v = np.asarray(vertices, dtype="<f4").reshape(-1, 3)
        f = np.asarray(indices, dtype="<u4").reshape(-1)
        key = hashlib.sha256(v.tobytes() + f.tobytes()).hexdigest()[:20]
        if key not in meshes:
            meshes[key] = [len(chunks), v.size, f.size]
            chunks.extend(v.tobytes())
            chunks.extend(f.tobytes())
        return key

    b = build(TASKS["place"])
    visible = []
    for i, src in enumerate(b.shape_source):
        if src is None or not b.shape_flags[i] & 1:
            continue
        color = getattr(src, "color", None)
        visible.append(
            {
                "body": b.shape_body[i] + 1,
                "pose": list(b.shape_transform[i]),
                "scale": list(b.shape_scale[i]),
                "mesh": mesh(src.vertices, src.indices),
                "color": None if color is None else list(map(float, color[:3])),
            }
        )

    def collision(m):
        import mujoco as mj

        geoms = []
        for j in range(m.ngeom):
            kind = mj.mjtGeom(m.geom_type[j]).name[7:].lower()
            record = {
                "body": int(m.geom_bodyid[j]),
                "kind": kind,
                "scale": m.geom_size[j].tolist(),
                "pose": [*m.geom_pos[j], *m.geom_quat[j, [1, 2, 3, 0]]],
            }
            if kind == "mesh":
                mid = m.geom_dataid[j]
                base = m.mesh_vertadr[mid]
                v = m.mesh_vert[base : base + m.mesh_vertnum[mid]]
                hull = ConvexHull(v)
                faces = hull.simplices.copy()
                a, b, c = v[faces].transpose(1, 0, 2)
                reverse = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
                faces[reverse] = faces[reverse][:, ::-1]
                record["mesh"] = mesh(v, faces)
            elif kind not in ("box", "cylinder"):
                raise ValueError(kind)
            geoms.append(record)
        return geoms

    def save():
        (out / "geometry.bin").write_bytes(gzip.compress(chunks, compresslevel=6, mtime=0))
        return {"visual": visible, "meshes": meshes}

    return collision, save


def trace(m, raw, file):
    import mujoco as mj

    with np.load(raw) as a:
        q = a["qpos"]
        ticks = np.arange(0, len(q), 20)
        d = mj.MjData(m)
        poses = []
        for k in ticks:
            d.qpos[:] = q[k]
            mj.mj_kinematics(m, d)
            poses.append(np.c_[d.xpos, d.xquat[:, [1, 2, 3, 0]]])
        poses = np.asarray(poses)
        np.testing.assert_allclose(poses[:, m.body("part").id, :3], a["part"][ticks], atol=1.0e-7)
        phase = a["phase"]
        starts = np.r_[0, np.flatnonzero(phase[1:] != phase[:-1]) + 1]
        normal = a["normal"][ticks].reshape(len(ticks), -1, 2).min(2)
        if file.parent.name == "load":
            normal[:, 1] = a["cargo_normal"][ticks].min(1)
        samples = np.c_[
            poses.reshape(len(ticks), -1),
            normal,
            a["vertical"][ticks],
            a["contacts"][ticks],
            a["depth"][ticks] * 1000,
            a["rows"][ticks],
        ]
        file.write_bytes(gzip.compress(samples.astype("<f4").tobytes(), compresslevel=5, mtime=0))
        return [[float(v * H), phase[v]] for v in starts]


def site(bank, out, three):
    out.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(Path(__file__).with_name("viewer.html"), out / "index.html")
    shutil.copyfile(three / "build/three.min.js", out / "three.min.js")
    shutil.copyfile(three / "LICENSE", out / "three-license.txt")
    shutil.copyfile(source().parent.parent / "LICENSE", out / "franka-license.txt")
    collision, save = geometry(out)
    tasks = []
    rows = []
    for name in TASKS:
        folder = bank / name
        meta, m = load(folder)
        trials = json.loads((folder / "audit.json").read_text())
        (out / name).mkdir(exist_ok=True)
        for t in trials:
            seed = t["seed"]
            rows.append(dict(task=name, **t))
            t["phases"] = trace(m, folder / f"{seed:02}.npz", out / name / f"{seed}.bin")
        target = meta["task"]
        tasks.append(
            dict(
                **target,
                part=m.body("part").id,
                nbody=m.nbody,
                geometry=collision(m),
                trials=trials,
                nv=m.nv,
                weight=float(m.body_mass[m.body("part").id] * 9.81),
            )
        )
        print("EXPORTED", name, len(trials))
    (out / "catalog.json").write_text(json.dumps(dict(**save(), tasks=tasks), separators=(",", ":"), allow_nan=False))
    with (out / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    site(*map(Path, sys.argv[1:]))
