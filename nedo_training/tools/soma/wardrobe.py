"""Fit and certify procedural garment starts on baked SOMA bodies, before training."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import igl
import igl.copyleft.cgal as cgal
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(vertices, faces, body, triangles):
    # Coarsen the pilot's small folded triangles, then alternate fairing and clearance projection.
    if len(faces) > 7200:
        vertices, faces, _, _ = igl.decimate(np.asfortranarray(vertices), np.asfortranarray(faces, np.int32), 7200)
    if faces.ndim != 2 or not len(faces):
        return None
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    smooth = trimesh.smoothing.laplacian_calculation(mesh)
    boundary = np.unique(mesh.edges_sorted[trimesh.grouping.group_rows(mesh.edges_sorted, require_count=1)])
    weights = np.full((len(vertices), 1), 0.53)
    weights[boundary] = 0.15
    for _ in range(5):
        for _ in range(3):
            vertices = vertices + weights * (smooth @ vertices - vertices)
        d, _, closest, normals = igl.signed_distance(vertices, body, triangles, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)
        mask = d < 0.005
        vertices[mask] = closest[mask] + 0.005 * normals[mask]
        # Check the coordinates actually stored as float32.
        vertices = vertices.astype(np.float32).astype(float)
        cloth = trimesh.Trimesh(vertices, faces, process=False)
        if not (
            np.isfinite(vertices).all()
            and cloth.is_winding_consistent
            and cloth.area_faces.min() > 1e-6
            and cloth.edges_unique_length.min() >= 0.0025
            and cloth.face_angles.min() > 0.08
        ):
            continue
        if len(cgal.remesh_self_intersections(vertices, faces, True, True)[2]):
            continue
        if len(cgal.intersect_other(vertices, faces, body, triangles, True, True)[0]):
            continue
        d = igl.signed_distance(vertices, body, triangles, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
        if d.min() < 0.003:
            continue
        return (
            vertices,
            faces,
            {
                "gap_m": float(d.min()),
                "shortest_m": float(cloth.edges_unique_length.min()),
                "min_angle": float(cloth.face_angles.min()),
            },
        )
    return None


def build(job):
    pilot, baked, output, index = job
    sys.path.insert(0, str(pilot / "scripts"))
    import procedural_garments as garments  # noqa: PLC0415

    source = pilot / "out/soma_set_v2"
    rig = dict(np.load(source / "body_rig.npz"))
    triangles = rig["faces"].astype(np.int64)
    with np.load(baked / f"clip_{index:04d}.npz") as clip:
        body = clip["frames"][0].astype(float)
        identity = str(clip["body"])
    results = []
    for family in ("top", "skirt", "bottom", "dress"):
        rng = np.random.default_rng([4242, index, len(results), len(family)])
        record = {"body": identity, "family": family, "rejected": []}
        for attempt in range(3):
            _, (label, spec) = garments.sample_design(family, rng)
            if "pleats" in spec:
                # The pilot labels pleats but its skirt generator does not create them.
                spec["pleats"] = 0
                label = label.replace("_pleated", "")
            if family in ("bottom", "dress"):
                spec["offset"] = [0.010, 0.007, 0.005][attempt]
            v, f = garments.build_spec(spec, rig, body, triangles)
            raw = len(cgal.remesh_self_intersections(v, f, True)[2])
            result = fit(v, f, body, triangles)
            if result is None:
                record["rejected"].append({"label": label, "raw_intersections": raw})
                continue
            v, f, stats = result
            pinned = np.zeros(len(v), dtype=bool)
            if family in ("bottom", "skirt"):
                pinned = v[:, 1] > v[:, 1].max() - 0.015
            anchors = cKDTree(body).query(v[pinned])[1]
            path = output / f"{identity}_{family}.npz"
            np.savez(path, rest=v.astype(np.float32), faces=f, pinned=pinned, anchors=anchors)
            record.update(
                file=path.name,
                sha256=sha(path),
                label=label,
                vertices=len(v),
                spec=spec,
                raw_intersections=raw,
                **stats,
            )
            break
        results.append(record)
        print(identity, family, record.get("vertices", "excluded"), flush=True)  # noqa: T201
    (output / f"{identity}.json").write_text(json.dumps(results))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("baked", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.pilot / "out/soma_set_v2"
    count = len(json.loads((source / "bodies.json").read_text()))
    jobs = [(args.pilot.resolve(), args.baked, args.output, i) for i in range(count)]
    with ProcessPoolExecutor(args.workers) as pool:
        records = [row for rows in pool.map(build, jobs) for row in rows]
    (args.output / "wardrobe.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
