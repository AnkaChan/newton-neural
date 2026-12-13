"""Validate every gripper asset in this directory. Needs only numpy.

Run:  python check.py            (all assets)
      python check.py franka_hand robotiq_2f85

Checks per asset
----------------
1. closed      Each link is one closed, watertight, edge-manifold component.
2. outward     Each link has a positive signed volume (outward normals).
3. triangles   Total triangle count is at most ``MAX_TRIANGLES``.
4. tree        Parent indices, joint types, axes and limits are consistent;
               q_open and q_closed are inside the joint limits; closed
               kinematic loops (Robotiq 2F-85) stay closed for all u.
5. layout      FK at q = 0 (through grippers.py) reproduces the source
               layout: the world bounding box of every link matches the
               bounding box of the original source collision geometry
               (``ref_bounds_q0``, computed at build time with a separate FK).
6. penetrate   No finger-finger interpenetration for u = 0, 0.25, ..., 1
               (links of different finger groups, and links of one finger
               that are three or more joints apart), and no finger-palm
               interpenetration except for the first two links of a finger.
               Approximate: sample points of one link (vertices, edge
               midpoints, face centres) are tested against the other link
               with ray parity; a point counts only if it is deeper than
               ``PENETRATION_TOLERANCE``.
7. pinch       The tool origin lies between the two fingertip pads at u = 1
               and outside the fingertips. The fingertip gap (smallest
               distance between the two tip regions) is small and positive at
               u = 1, equals ``opening_m`` at u = 0, and does not increase
               while closing by more than ``GAP_INCREASE_TOLERANCE``. The
               fingertip groups do not touch. The tool frame is orthonormal
               and right-handed with x along the closing direction. Pad
               centres and gaps are recomputed here from the geometry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grippers  # noqa: E402

MAX_TRIANGLES = 4100  # "at most about 4,000"
LAYOUT_TOLERANCE = 2.5e-3  # [m] bounding-box error allowed after simplification
PENETRATION_TOLERANCE = 2.0e-4  # [m] sample points shallower than this do not count
MAX_CLOSED_GAP = 3.0e-3  # [m]
GAP_INCREASE_TOLERANCE = 1.0e-3  # [m]
U_SAMPLES = (0.0, 0.25, 0.5, 0.75, 1.0)
TIP_RADIUS = 0.015  # [m] radius of the fingertip region around a pad centre


# ----------------------------------------------------------------------------
# geometry helpers (numpy only; also used by build_assets.py and render_previews.py)
# ----------------------------------------------------------------------------
def link_mesh(asset, link):
    """Vertices [n,3] (link-local, float64) and faces [m,3] of one link, re-indexed."""
    ids = np.nonzero(asset.vertex_link == link)[0]
    remap = -np.ones(len(asset.vertices), dtype=np.int64)
    remap[ids] = np.arange(len(ids))
    faces = asset.faces[asset.vertex_link[asset.faces[:, 0]] == link]
    return asset.vertices[ids].astype(np.float64), remap[faces]


def closed_report(vertices, faces):
    """Edge statistics of a triangle mesh: (is_closed_oriented_manifold, components, message)."""
    if len(faces) == 0:
        return False, 0, "no faces"
    if faces.min() < 0 or faces.max() >= len(vertices):
        return False, 0, "face index out of range"
    if len(np.unique(faces)) != len(vertices):
        return False, 0, "unreferenced vertices"
    if np.any(faces[:, 0] == faces[:, 1]) or np.any(faces[:, 1] == faces[:, 2]) or np.any(faces[:, 0] == faces[:, 2]):
        return False, 0, "degenerate face"
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = directed[:, 0].astype(np.int64) * len(vertices) + directed[:, 1]
    reverse = directed[:, 1].astype(np.int64) * len(vertices) + directed[:, 0]
    unique, counts = np.unique(key, return_counts=True)
    if np.any(counts != 1):
        return False, 0, f"{int(np.sum(counts != 1))} directed edges used more than once (non-manifold or flipped)"
    if not np.array_equal(unique, np.unique(reverse)):
        missing = len(np.setdiff1d(unique, reverse))
        return False, 0, f"{missing} boundary edges (not watertight)"
    # connected components by union-find over faces
    parent = np.arange(len(vertices))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in directed:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    components = len({find(i) for i in range(len(vertices))})
    return True, components, "ok"


def signed_volume(vertices, faces):
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


_RAY = np.array([0.5345224838, 0.2672612419, 0.8017837257])  # generic direction


def points_inside(points, vertices, faces, chunk=512):
    """Inside test by ray parity for a closed mesh. points [n,3] -> bool [n]."""
    a = vertices[faces[:, 0]]
    e1 = vertices[faces[:, 1]] - a
    e2 = vertices[faces[:, 2]] - a
    pvec = np.cross(_RAY, e2)  # [m,3]
    det = np.einsum("ij,ij->i", e1, pvec)
    ok = np.abs(det) > 1e-18
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    inside = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk]
        tvec = p[:, None, :] - a[None, :, :]  # [n,m,3]
        u = np.einsum("nmj,mj->nm", tvec, pvec) * inv
        qvec = np.cross(tvec, e1[None, :, :])
        v = np.einsum("nmj,j->nm", qvec, _RAY) * inv
        t = np.einsum("nmj,mj->nm", qvec, e2) * inv
        hit = ok[None, :] & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        inside[start : start + chunk] = hit.sum(axis=1) % 2 == 1
    return inside


def closest_on_mesh(points, vertices, faces, chunk=256):
    """Closest point on a triangle mesh for each query point.

    Returns (closest [n,3], distance [n]). Brute force, vectorised.
    """
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    ab, ac = b - a, c - a
    best = np.empty((len(points), 3))
    best_d = np.empty(len(points))
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk][:, None, :]  # [n,1,3]
        ap = p - a[None]
        d1 = np.einsum("nmj,mj->nm", ap, ab)
        d2 = np.einsum("nmj,mj->nm", ap, ac)
        bp = p - b[None]
        d3 = np.einsum("nmj,mj->nm", bp, ab)
        d4 = np.einsum("nmj,mj->nm", bp, ac)
        cp = p - c[None]
        d5 = np.einsum("nmj,mj->nm", cp, ab)
        d6 = np.einsum("nmj,mj->nm", cp, ac)
        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = va + vb + vc
            v = np.where(np.abs(denom) > 1e-30, vb / denom, 0.0)
            w = np.where(np.abs(denom) > 1e-30, vc / denom, 0.0)
            # region tests in the order of Ericson, "Real-Time Collision Detection" 5.1.5
            t_ab = np.where(np.abs(d1 - d3) > 1e-30, d1 / (d1 - d3), 0.0)
            t_ac = np.where(np.abs(d2 - d6) > 1e-30, d2 / (d2 - d6), 0.0)
            t_bc = np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-30, (d4 - d3) / ((d4 - d3) + (d5 - d6)), 0.0)
        cond_a = (d1 <= 0) & (d2 <= 0)
        cond_b = (d3 >= 0) & (d4 <= d3)
        cond_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        cond_c = (d6 >= 0) & (d5 <= d6)
        cond_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        cond_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        # barycentric (v along ab, w along ac), chosen by the first matching region
        bv = np.select([cond_a, cond_b, cond_ab, cond_c, cond_ac, cond_bc], [0.0, 1.0, t_ab, 0.0, 0.0, 1.0 - t_bc], v)
        bw = np.select([cond_a, cond_b, cond_ab, cond_c, cond_ac, cond_bc], [0.0, 0.0, 0.0, 1.0, t_ac, t_bc], w)
        q = a[None] + bv[..., None] * ab[None] + bw[..., None] * ac[None]
        d = np.linalg.norm(q - p, axis=2)
        j = np.argmin(d, axis=1)
        rows = np.arange(len(j))
        best[start : start + chunk] = q[rows, j]
        best_d[start : start + chunk] = d[rows, j]
    return best, best_d


def sample_points(vertices, faces):
    """Vertices, edge midpoints and face centres of a mesh."""
    tri = vertices[faces]
    mids = (tri + np.roll(tri, -1, axis=1)).reshape(-1, 3) / 2.0
    return np.concatenate([vertices, np.unique(np.round(mids, 9), axis=0), tri.mean(axis=1)])


def world_link_meshes(asset, q):
    """List of (vertices_world, faces) for every link at joint values q."""
    transforms = grippers.link_transforms(asset, q)
    out = []
    for link in range(asset.num_links):
        v, f = link_mesh(asset, link)
        out.append((v @ transforms[link, :3, :3].T + transforms[link, :3, 3], f))
    return out


def penetration_depth(mesh_a, mesh_b):
    """Largest depth [m] of a sample point of one mesh inside the other (0 if none)."""
    depth = 0.0
    for (va, fa), (vb, fb) in ((mesh_a, mesh_b), (mesh_b, mesh_a)):
        lo, hi = vb.min(0), vb.max(0)
        pts = sample_points(va, fa)
        pts = pts[np.all((pts > lo) & (pts < hi), axis=1)]
        if len(pts) == 0:
            continue
        inside = points_inside(pts, vb, fb)
        if inside.any():
            _, d = closest_on_mesh(pts[inside], vb, fb)
            depth = max(depth, float(d.max()))
    return depth


def group_gap(meshes, group_a, group_b):
    """Smallest distance [m] between two link groups, with the closest point pair.

    Sample-based (vertices, edge midpoints, face centres against triangles),
    so it is an upper bound of the exact distance.
    """
    best = (np.inf, None, None)
    for i in group_a:
        for j in group_b:
            for (va, fa), (vb, fb), swap in ((meshes[i], meshes[j], False), (meshes[j], meshes[i], True)):
                pts = sample_points(va, fa)
                closest, d = closest_on_mesh(pts, vb, fb)
                k = int(np.argmin(d))
                if d[k] < best[0]:
                    best = (float(d[k]), closest[k], pts[k]) if swap else (float(d[k]), pts[k], closest[k])
    return best  # (distance, point on group a, point on group b)


def pinch_groups(asset):
    return [[int(i) for i in row if i >= 0] for row in asset.pinch_links]


def pad_centres(asset):
    """Pad centre of each fingertip group: its surface point closest to the tool origin at u = 1.

    Returns two tuples (link, point in link-local coordinates, distance to the tool origin).
    """
    meshes = world_link_meshes(asset, asset.q_closed)
    transforms = grippers.link_transforms(asset, asset.q_closed)
    origin = asset.tool[:3, 3]
    out = []
    for group in pinch_groups(asset):
        distance, link, world = min(
            ((d[0], i, c[0]) for i in group for c, d in [closest_on_mesh(origin[None], *meshes[i])]), key=lambda r: r[0]
        )
        out.append((link, transforms[link, :3, :3].T @ (world - transforms[link, :3, 3]), float(distance)))
    return out


def tip_regions(asset, radius=None):
    """Faces of each fingertip group within ``radius`` of its pad centre (taken at u = 1).

    Returns, for both groups, a list of (link, local face indices of that link).
    """
    radius = TIP_RADIUS if radius is None else radius
    meshes = world_link_meshes(asset, asset.q_closed)
    transforms = grippers.link_transforms(asset, asset.q_closed)
    regions = []
    for group, (link, local, _) in zip(pinch_groups(asset), pad_centres(asset)):
        centre = transforms[link, :3, :3] @ local + transforms[link, :3, 3]
        region = []
        for i in group:
            v, f = meshes[i]
            tri = v[f]
            near = np.linalg.norm(tri.mean(axis=1) - centre, axis=1) <= radius
            near |= (np.linalg.norm(tri - centre, axis=2) <= radius).any(axis=1)
            if near.any():
                region.append((i, np.nonzero(near)[0]))
        regions.append(region)
    return regions


def _dense_samples(vertices, faces):
    """Corners, edge midpoints, centres and centres of the four sub-triangles of every face."""
    tri = vertices[faces]
    mids = (tri + np.roll(tri, -1, axis=1)) / 2.0
    corners = np.concatenate([(tri[:, k] + mids[:, k] + mids[:, k - 1]) / 3.0 for k in range(3)])
    return np.concatenate([tri.reshape(-1, 3), mids.reshape(-1, 3), tri.mean(axis=1), mids.mean(axis=1), corners])


def fingertip_gap(asset, q, regions):
    """Fingertip gap [m] at joint values q: smallest distance between the two tip regions."""
    meshes = world_link_meshes(asset, q)
    best = np.inf
    if not regions[0] or not regions[1]:
        return best  # no fingertip surface near the tool origin
    for region_a, region_b in ((regions[0], regions[1]), (regions[1], regions[0])):
        points = np.concatenate([_dense_samples(meshes[i][0], meshes[i][1][faces]) for i, faces in region_a])
        for j, faces in region_b:
            _, d = closest_on_mesh(points, meshes[j][0], meshes[j][1][faces])
            best = min(best, float(d.min()))
    return best


def tree_distance(link_parent, i, j):
    """Number of joints on the path between two links."""
    path_i, path_j = [i], [j]
    while link_parent[path_i[-1]] >= 0:
        path_i.append(int(link_parent[path_i[-1]]))
    while link_parent[path_j[-1]] >= 0:
        path_j.append(int(link_parent[path_j[-1]]))
    common = next(k for k in path_i if k in path_j)
    return path_i.index(common) + path_j.index(common)


def pair_is_tested(finger, link_parent, i, j):
    """Whether a pair of links is tested for interpenetration.

    Not tested: links closer than three joints in the tree when they belong to the same
    finger group (neighbours overlap at their joints), and the palm against the first two
    links of a finger (they sit at the knuckle, where the source collision shapes overlap
    the palm by design).
    """
    distance = tree_distance(link_parent, i, j)
    if finger[i] == finger[j] or finger[i] < 0 or finger[j] < 0:
        return distance >= 3
    return True


def self_penetration(asset, meshes):
    """Worst finger-finger and finger-palm penetration: two (depth, name_a, name_b) tuples."""
    finger = asset.link_finger
    allowed = {tuple(sorted(p)) for p in asset.meta.get("allowed_overlap_pairs", [])}
    worst_ff, worst_fp = (0.0, "", ""), (0.0, "", "")
    for i in range(asset.num_links):
        for j in range(i + 1, asset.num_links):
            if not pair_is_tested(finger, asset.link_parent, i, j):
                continue
            if tuple(sorted((asset.link_names[i], asset.link_names[j]))) in allowed:
                continue
            (va, _), (vb, _) = meshes[i], meshes[j]
            if np.any(va.min(0) > vb.max(0)) or np.any(vb.min(0) > va.max(0)):
                continue
            entry = (penetration_depth(meshes[i], meshes[j]), asset.link_names[i], asset.link_names[j])
            if finger[i] >= 0 and finger[j] >= 0:  # two finger links (also of one finger)
                worst_ff = max(worst_ff, entry)
            else:
                worst_fp = max(worst_fp, entry)
    return worst_ff, worst_fp


# ----------------------------------------------------------------------------
# the checks
# ----------------------------------------------------------------------------
def check_asset(name):
    """Return (list of (check, ok, detail), summary dict)."""
    asset = grippers.load(name)
    results = []
    num_links = asset.num_links

    # 1 + 2: closed, one component, outward
    bad_closed, bad_volume = [], []
    for link in range(num_links):
        v, f = link_mesh(asset, link)
        ok, components, message = closed_report(v, f)
        if not ok or components != 1:
            bad_closed.append(f"{asset.link_names[link]}: {message}, {components} components")
        elif signed_volume(v, f) <= 0:
            bad_volume.append(asset.link_names[link])
    results.append(("closed", not bad_closed, "; ".join(bad_closed) or f"{num_links} links, each one closed component"))
    results.append(("outward", not bad_volume and not bad_closed, ", ".join(bad_volume) or "all signed volumes > 0"))

    # 3: triangle budget
    results.append(("triangles", len(asset.faces) <= MAX_TRIANGLES, f"{len(asset.faces)} (limit {MAX_TRIANGLES})"))

    # 4: tree
    problems = []
    if asset.link_parent[0] != -1 or np.any(asset.link_parent[1:] < 0):
        problems.append("link 0 must be the only root")
    if np.any(asset.link_parent[1:] >= np.arange(1, num_links)):
        problems.append("a parent index is not smaller than its child")
    moving = asset.joint_type != grippers.JOINT_FIXED
    if not np.allclose(np.linalg.norm(asset.joint_axis[moving], axis=1), 1.0, atol=1e-6):
        problems.append("joint axis is not a unit vector")
    rotation = asset.joint_origin[:, :3, :3]
    if not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-6):
        problems.append("joint_origin is not a rigid transform")
    for label, q in (("q_open", asset.q_open), ("q_closed", asset.q_closed)):
        if np.any(q[~moving] != 0):
            problems.append(f"{label} is not 0 for a fixed joint")
        if np.any(q < asset.joint_lower - 1e-6) or np.any(q > asset.joint_upper + 1e-6):
            problems.append(f"{label} is outside the joint limits")
    if not np.array_equal(asset.vertex_link[asset.faces], np.repeat(asset.vertex_link[asset.faces[:, :1]], 3, axis=1)):
        problems.append("a face uses vertices of two links")
    with np.load(grippers.asset_path(name)) as data:
        reference = data["ref_bounds_q0"]
        loop_links, loop_points = data["loop_links"], data["loop_points"]
    loop_error = 0.0
    for u in np.linspace(0.0, 1.0, 9):  # closed kinematic loops must stay closed along the grasp motion
        transforms = grippers.link_transforms(asset, grippers.joint_values(asset, u))
        for (link_a, link_b), (point_a, point_b) in zip(loop_links, loop_points):
            world_a = transforms[link_a, :3, :3] @ point_a + transforms[link_a, :3, 3]
            world_b = transforms[link_b, :3, :3] @ point_b + transforms[link_b, :3, 3]
            loop_error = max(loop_error, float(np.linalg.norm(world_a - world_b)))
    if loop_error > 1e-5:
        problems.append(f"a closed loop opens by {loop_error * 1e3:.2f} mm")
    detail = f"{int(moving.sum())} moving joints, limits respected"
    if len(loop_links):
        detail += f", {len(loop_links)} closed loops stay closed (error {loop_error * 1e6:.2f} um)"
    results.append(("tree", not problems, "; ".join(problems) or detail))

    # 5: FK at q = 0 against the source layout
    meshes0 = world_link_meshes(asset, np.zeros(num_links))
    error = max(
        float(np.abs(np.stack([v.min(0), v.max(0)]) - reference[link]).max()) for link, (v, _) in enumerate(meshes0)
    )
    results.append(("layout", error <= LAYOUT_TOLERANCE, f"max bounding-box error {error * 1e3:.2f} mm at q = 0"))

    # 6: interpenetration along the grasp motion
    worst_ff, worst_fp = (0.0, "", ""), (0.0, "", "")
    meshes_by_u = {}
    for u in U_SAMPLES:
        meshes_by_u[u] = world_link_meshes(asset, grippers.joint_values(asset, u))
        ff, fp = self_penetration(asset, meshes_by_u[u])
        worst_ff = max(worst_ff, (*ff, u))
        worst_fp = max(worst_fp, (*fp, u))
    detail = f"finger-finger max depth {worst_ff[0] * 1e3:.2f} mm"
    if worst_ff[0] > 0:
        detail += f" ({worst_ff[1]} / {worst_ff[2]} at u={worst_ff[3]})"
    detail += f"; finger-palm max depth {worst_fp[0] * 1e3:.2f} mm"
    if worst_fp[0] > 0:
        detail += f" ({worst_fp[1]} / {worst_fp[2]} at u={worst_fp[3]})"
    ok = worst_ff[0] <= PENETRATION_TOLERANCE and worst_fp[0] <= PENETRATION_TOLERANCE
    results.append(("penetrate", ok, detail))

    # 7: pinch point and tool frame
    group_a, group_b = pinch_groups(asset)
    min_distance, point_a, point_b = group_gap(meshes_by_u[1.0], group_a, group_b)
    origin, x_axis, z_axis = asset.tool[:3, 3], asset.tool[:3, 0], asset.tool[:3, 2]
    problems = []
    rot = asset.tool[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-6) or np.linalg.det(rot) < 0.999:
        problems.append("tool frame is not orthonormal right-handed")
    pads = pad_centres(asset)  # recomputed from the geometry, not read from the file
    transforms1 = grippers.link_transforms(asset, asset.q_closed)
    pads1 = [transforms1[link, :3, :3] @ local + transforms1[link, :3, 3] for link, local, _ in pads]
    reach = [distance for _, _, distance in pads]
    for k, (link, local, _) in enumerate(pads):
        if link != asset.pad_link[k] or np.linalg.norm(local - asset.pad_point[k]) > 1e-3:
            problems.append(f"stored pad centre {k} differs from the recomputed one")
    regions = tip_regions(asset)
    gap1 = fingertip_gap(asset, asset.q_closed, regions)
    gap0 = fingertip_gap(asset, asset.q_open, regions)
    side_a = float((pads1[0] - origin) @ x_axis)
    side_b = float((pads1[1] - origin) @ x_axis)
    if any(points_inside(origin[None], *meshes_by_u[1.0][i])[0] for i in group_a + group_b):
        problems.append("tool origin is inside a fingertip")
    if not (side_a < 0 < side_b):
        problems.append(f"tool origin is not between the pads along x (a {side_a * 1e3:.2f} mm, b {side_b * 1e3:.2f} mm)")
    if max(reach) > MAX_CLOSED_GAP:
        problems.append(f"tool origin is {max(reach) * 1e3:.1f} mm from a fingertip")
    pad_direction = (pads1[1] - pads1[0]) / np.linalg.norm(pads1[1] - pads1[0])
    if pad_direction @ x_axis < 0.8:
        problems.append("tool x is not along the closing direction (pad to pad)")
    closing = point_b - point_a
    if min_distance > 1e-5 and (closing / np.linalg.norm(closing)) @ x_axis < 0.5:
        problems.append("tool x is not along the closing direction (closest points)")
    if not 0.0 < min_distance <= MAX_CLOSED_GAP:
        problems.append(f"smallest fingertip distance at u=1 is {min_distance * 1e3:.2f} mm")
    if not 0.0 < gap1 <= MAX_CLOSED_GAP:
        problems.append(f"gap at u=1 is {gap1 * 1e3:.2f} mm")
    if abs(gap1 - asset.closed_gap_m) > 2e-4:
        problems.append(f"closed_gap_m {asset.closed_gap_m * 1e3:.2f} mm differs from measured {gap1 * 1e3:.2f} mm")
    if abs(gap0 - asset.opening_m) > 2e-4:
        problems.append(f"opening_m {asset.opening_m * 1e3:.1f} mm differs from measured {gap0 * 1e3:.1f} mm")
    if gap0 < 10 * gap1 or gap0 < 0.02:
        problems.append(f"opening {gap0 * 1e3:.1f} mm is too small")
    if np.any(np.diff(asset.gap_table[:, 1]) > GAP_INCREASE_TOLERANCE):
        problems.append("fingertip gap increases while closing")
    if np.any(asset.gap_table[:, 2] <= 0):
        problems.append("fingertip groups touch before u = 1")
    protrusion = max(float(((v - origin) @ z_axis).max()) for u in U_SAMPLES for v, _ in meshes_by_u[u])
    detail = (
        f"gap u=0 {gap0 * 1e3:.1f} mm, u=1 {gap1 * 1e3:.2f} mm (smallest link distance {min_distance * 1e3:.2f} mm); "
        f"origin to pads {reach[0] * 1e3:.2f}/{reach[1] * 1e3:.2f} mm; protrusion past pinch along z {protrusion * 1e3:.1f} mm"
    )
    results.append(("pinch", not problems, "; ".join(problems) + (" | " if problems else "") + detail))

    summary = {
        "links": num_links,
        "triangles": len(asset.faces),
        "vertices": len(asset.vertices),
        "opening_mm": asset.opening_m * 1e3,
    }
    return results, summary


def main(argv):
    selected = argv[1:] or grippers.names()
    failed = 0
    for name in selected:
        results, summary = check_asset(name)
        status = "PASS" if all(ok for _, ok, _ in results) else "FAIL"
        print(
            f"[{status}] {name}: {summary['links']} links, {summary['triangles']} triangles, "
            f"{summary['vertices']} vertices, opening {summary['opening_mm']:.1f} mm"
        )
        for check, ok, detail in results:
            print(f"    {'ok  ' if ok else 'FAIL'} {check:10s} {detail}")
        failed += status == "FAIL"
    print(f"{len(selected) - failed}/{len(selected)} assets passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
