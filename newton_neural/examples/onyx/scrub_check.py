# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run in Blender. Inspect the glove surface, topology, handle clearance."""

import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))
from onyx import chassis, shell
from scrub_latex import deform, materials, shell_mesh
from wash_glove import forearm_frame, mount

root = Path(os.environ["RUN"])
d = np.load(root / "sim.npz")
data = dict(np.load(root / "glove.npz"))
faces = d["skin_tri"].tolist()
idx = [set(f) for f in faces]
skin = d["pos"][:, int(d["n"]) : int(d["first"])]
ob = shell_mesh(data, materials())
ob.modifiers["Latex and flock"].show_viewport = False


def crossings(p):
    tree = BVHTree.FromPolygons(p.tolist(), faces, all_triangles=True)
    return sum(i < j and idx[i].isdisjoint(idx[j]) for i, j in tree.overlap(tree))


def forearm_meshes():
    arm = shell("Forearm", np.zeros(3), np.array([0, 0, 0.288]), 0.051, None)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for part in arm.children_recursive:
        if part.type != "MESH":
            continue
        ev = part.evaluated_get(depsgraph)
        co = [ev.matrix_world @ v.co for v in ev.data.vertices]
        yield (
            part.name,
            BVHTree.FromPolygons(co, [f.vertices[:] for f in ev.data.polygons]),
        )


def check_arm(side, surface, wrist, arm):
    # Test the cuff and two adjacent palm rows in shell-local coordinates.
    local = (surface[:, :1160] - wrist[:, None]) @ arm + [0, 0, 0.288]
    triangles = [f for f in faces if max(f) < 1160]
    for i, points in enumerate(local):
        tree = BVHTree.FromPolygons(points.tolist(), triangles, all_triangles=True)
        for part, solid in pieces:
            assert not tree.overlap(solid), (side, i, part)


def lower_body_mesh():
    root, _, chest, head, _ = chassis()
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    verts = []
    tris = []
    moving = set(chest.children_recursive + head.children_recursive)
    for part in root.children_recursive:
        if part.type != "MESH" or part in moving:
            continue
        ev = part.evaluated_get(depsgraph)
        ev.data.calc_loop_triangles()
        offset = len(verts)
        tris.extend(tuple(offset + i for i in tri.vertices) for tri in ev.data.loop_triangles)
        verts.extend(ev.matrix_world @ v.co for v in ev.data.vertices)
    assert verts and tris
    return BVHTree.FromPolygons(verts, tris, all_triangles=True)


def check_lower_body(surface):
    fixed = lower_body_mesh()
    for i, points in enumerate(surface):
        tree = BVHTree.FromPolygons(points.tolist(), faces, all_triangles=True)
        assert not tree.overlap(fixed), ("lower body", i)
    # Check the render surface near the knee as well.
    glove = shell_mesh(data, materials(), left=True)
    for i in range(174, len(surface), 12):
        deform(glove, surface[i])
        ev = glove.evaluated_get(bpy.context.evaluated_depsgraph_get())
        ev.data.calc_loop_triangles()
        verts = np.empty(3 * len(ev.data.vertices), "f")
        ev.data.vertices.foreach_get("co", verts)
        if i == 174:
            triangles = [t.vertices[:] for t in ev.data.loop_triangles]
        tree = BVHTree.FromPolygons(verts.reshape(-1, 3).tolist(), triangles, all_triangles=True)
        assert not tree.overlap(fixed), ("lower body render surface", i)


pieces = list(forearm_meshes())
assert pieces
_, elbow, wrist = mount(d["hand"], d["axis"])
check_arm("right", skin, wrist, forearm_frame(elbow, wrist))
for pose in ["closed", "open", "flat"]:
    assert crossings(data[pose]) == 0
edges = np.sort(np.vstack([np.array(faces)[:, [j, (j + 1) % 3]] for j in range(3)]), axis=1)
unique, counts = np.unique(edges, axis=0, return_counts=True)
assert len(idx) + len(skin[0]) - len(unique) == 1 and (counts == 1).sum() == 40 and max(counts) == 2
assert set(np.unique(unique[counts == 1])) == set(range(40))
with np.load(root / "lid.npz") as left:
    assert len(left["pos"]) == len(skin)
    np.testing.assert_array_equal(left["skin_tri"], faces)
    check_lower_body(left["pos"])
    check_arm("left", left["pos"], left["wrist"], left["arm"])
    for i, p in enumerate(left["pos"]):
        assert not crossings(p), ("left", i)
gap = 1.0
for i, p in enumerate(skin):
    assert not crossings(p), i
    deform(ob, p)
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    v = np.empty(3 * len(ev.data.vertices), "f")
    ev.data.vertices.foreach_get("co", v)
    q = d["body"][i]
    local = (v.reshape(-1, 3) - q[:3]) @ np.array(Quaternion(np.roll(q[3:], 1)).to_matrix())
    # Compare against the finite handle, raised band and rounded end.
    radial = np.linalg.norm(local[:, :2], axis=1)
    h = local[:, 2]
    shaft = np.maximum(radial - 0.012, h - 0.222)
    band = np.maximum(radial - 0.0122, abs(h - 0.211) - 0.003)
    cap = (np.hypot(radial / 0.012, (h - 0.222) / 0.010) - 1.0) * 0.010
    gap = min(gap, shaft.min(), band.min(), cap.min())
assert gap > 0, gap
report = {
    "samples": len(skin),
    "skin_triangle_crossings": 0,
    "left_triangle_crossings": 0,
    "left_lower_body_crossings": 0,
    "cuff_forearm_crossings": 0,
    "open_boundary_edges": 40,
    "subdivision_vertex_clearance_mm": 1000 * gap,
}
print(report)
(root / "skin_check.json").write_text(json.dumps(report, indent=2))
