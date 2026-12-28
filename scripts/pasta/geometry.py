"""Build meshes from the recorded plate, food, coating and utensil samples."""

import json
import os
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[2] / "data" / "pasta"
S = 0.01


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def geo(name, v, f, mat, coll, smooth=True):
    v = np.ascontiguousarray(v.reshape(-1, 3) * S, dtype="f")
    f = np.ascontiguousarray(f, dtype="i")
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(v))
    mesh.vertices.foreach_set("co", v.ravel())
    mesh.loops.add(f.size)
    mesh.loops.foreach_set("vertex_index", f.ravel())
    mesh.polygons.add(len(f))
    mesh.polygons.foreach_set("loop_start", np.arange(0, f.size, f.shape[1], dtype="i"))
    if smooth:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    mesh.update(calc_edges=True)
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    mesh.materials.append(mat)
    return obj


def tubes(shape):
    count, h, n = shape[:3]
    b = np.arange(count * h * n, dtype="i").reshape(count, h, n)[:, :-1]
    c = np.roll(b, -1, axis=2)
    return np.stack((b, c, c + n, b + n), axis=-1).reshape(-1, 4)


def strands(p, film, n, steps):
    # Rotate the 8 angular bins to keep adjacent tube sections aligned at branch cuts.
    t = unit(np.gradient(p, axis=1))
    u = unit(film[:, :, :3].view("f"))
    v = unit(np.cross(t, u))
    u = np.cross(v, t)
    vol = film[:, :, 3:].astype("f") * (8.0 / 16777216.0)

    def proj(a, b):
        return np.sum(a[:, 1:] * b[:, :-1], axis=2)

    angle = np.arctan2(proj(u, v) - proj(v, u), proj(u, u) + proj(v, v))
    spin = np.pad(-np.cumsum(angle, axis=1), ((0, 0), (1, 0)))
    a = (np.arange(n) * 2 * np.pi / n + spin[:, :, None]).astype("f")
    ring = u[:, :, None, :] * np.cos(a)[..., None] + v[:, :, None, :] * np.sin(a)[..., None]
    bins = a * (4 / np.pi)
    lo = np.floor(bins).astype(int)
    mix = bins - lo
    coat = (1 - mix) * np.take_along_axis(vol, lo % 8, 2) + mix * np.take_along_axis(vol, (lo + 1) % 8, 2)
    # Catmull-Rom centerline coinciding with all 64 solver nodes.
    idx = np.arange(63 * steps + 1) / steps
    j = np.minimum(62, idx.astype(int))
    y = (idx - j)[None, :, None]
    a, b = p[:, j], p[:, j + 1]
    m = (b - p[:, np.maximum(j - 1, 0)]) * 0.5
    k = (p[:, np.minimum(j + 2, 63)] - a) * 0.5
    c = 3 * (b - a) - 2 * m - k
    d = 2 * (a - b) + m + k
    center = a + y * (m + y * (c + y * d))
    tangent = unit(m + y * (2 * c + y * 3 * d))
    r = ring[:, j] * (1 - y[..., None]) + ring[:, j + 1] * y[..., None]
    tang = tangent[:, :, None, :]
    r = unit(r - tang * (tang * r).sum(-1, keepdims=True))
    coat = coat[:, j] * (1 - y) + coat[:, j + 1] * y
    radius = np.sqrt(1.12**2 + 20 * coat / (np.pi * (230 / 63)))
    verts = center[:, :, None] + radius[..., None] * r
    # Short rounded cut ends, kept distinct from the sauce.
    caps = []
    for ii, sign in [(0, -1), (-1, 1)]:
        edge = center[:, ii, None] + sign * 0.155 * tangent[:, ii, None]
        caps.append(np.stack([edge + 0.89 * r[:, ii], edge + 0.005 * r[:, ii]], axis=1))
    verts = np.concatenate([caps[0][:, ::-1], verts, caps[1]], axis=1)
    h = np.pad(radius - 1.12, ((0, 0), (2, 2), (0, 0)))
    return verts, h


def minced(ingredients):
    # Each piece follows the orientation and stretch of its four simulation nodes.
    x = ingredients[:, :3].reshape(-1, 4, 3)
    ctr = x.mean(1)
    edge = -ingredients[::4, 3]
    axes = (x[:, 0:1] + x[:, 1:] - 2 * ctr[:, None]) * 0.5
    rng = np.random.default_rng(128)
    lat = np.linspace(-1.567, 1.567, 9)[:, None]
    a = np.linspace(0, 2 * np.pi, 13, endpoint=False)[None]
    xyz = np.stack([np.cos(a) * np.cos(lat), np.sin(a) * np.cos(lat), np.ones_like(a) * np.sin(lat)], -1)
    xyz = np.sign(xyz) * abs(xyz) ** 0.78
    lump = (
        xyz[None]
        * rng.uniform(0.68, 1.29, (len(x), 9, 13, 1))
        * rng.uniform(0.81, 1.18, (len(x), 1, 1, 3))
        * [3.2, 2.4, 1.8]
    )
    lump[:, :, :, 2] += 0.34 * np.sin(lump[:, :, :, 0] * 2)
    off = np.einsum("mijk,mkl->mijl", lump, axes)
    bound = np.linalg.norm(x - ctr[:, None], axis=-1).max(1) + edge * 0.6
    off *= np.minimum(1, bound[:, None, None, None] / np.maximum(np.linalg.norm(off, axis=-1, keepdims=True), 1e-9))
    return ctr[:, None, None] + off


def garnish(verts, mats, coll):
    """Attach flecks of seasoning and cheese to the swept surface in strand coordinates."""
    rng = np.random.default_rng(43361)
    n = verts.shape[0] * 19
    row = rng.integers(verts.shape[0], size=n)
    col = rng.integers(1, 63, size=n) * (verts.shape[1] - 5) // 63 + 2
    lane = rng.integers(verts.shape[2], size=n)
    at = verts[row, col, lane]
    along = unit(verts[row, col + 1, lane] - verts[row, col - 1, lane])
    cross = unit(verts[row, col, (lane + 1) % verts.shape[2]] - verts[row, col, lane - 1])
    normal = unit(np.cross(cross, along))
    angle = rng.normal(0.0, 0.68, size=(n, 1))
    u = np.cos(angle) * along + np.sin(angle) * cross
    v = np.cos(angle) * cross - np.sin(angle) * along
    # Short torn slivers. The base is embedded in the coating.
    kind = rng.choice(3, n, p=[0.49, 0.33, 0.18])
    length = (rng.uniform(0.32, 1.15, n) * np.choose(kind, [0.46, 1.96, 1.34]))[:, None, None]
    width = (rng.uniform(0.19, 0.62, n) * np.choose(kind, [0.56, 0.84, 1.15]))[:, None, None]
    t = np.linspace(-1, 1, 6)[None, :, None]
    theta = np.arange(6)[None, None, :] * (np.pi / 3)
    scale = np.sqrt(1 - 0.78 * t * t) * rng.uniform(0.6, 1.35, (n, 6, 6))
    x = length * t
    y = width * (np.cos(theta) * scale + 0.22 * np.sin(4 * t))
    z = width * (0.58 * np.sin(theta) * scale + 0.44 * t * t + 0.06)
    q = (
        at[:, None, None]
        + u[:, None, None] * x[..., None]
        + v[:, None, None] * y[..., None]
        + normal[:, None, None] * z[..., None]
    )
    for k, name in enumerate(["Cracked pepper", "Grated Parmesan", "Parsley"]):
        flake = q[kind == k]
        geo(name, flake, tubes(flake.shape), mats[name], coll, False)


def pulp_texture(food, mats, coll):
    """Small ragged bits of tomato and soffritto carried by the recorded parcels."""
    rng = np.random.default_rng(430)
    n = len(food)
    lat = np.linspace(-1.56, 1.56, 7)[None, :, None]
    theta = np.arange(9)[None, None, :] * 2 * np.pi / 9
    patch = np.stack(np.broadcast_arrays(np.cos(lat) * np.cos(theta), np.cos(lat) * np.sin(theta), np.sin(lat)), -1)
    r = np.cbrt(np.maximum(0.001, food[:, 11]) / 16.0)[:, None, None, None]
    offset = unit(rng.normal(size=(n, 3)))[:, None, None, :] * 1.51
    lump = patch * rng.uniform(0.78, 1.22, (n, 7, 9, 1)) * rng.uniform(0.90, 1.96, (n, 1, 1, 3))
    bits = food[:, None, None, :3] + (lump + offset) * r
    geo("Tomato pulp", bits, tubes(bits.shape), mats["Flesh"], coll)
    # Anchor grated cheese and chopped herbs to the top of each raised piece.
    # All local distances shrink with the remaining volume of a parcel.
    t = np.linspace(-1.0, 1.0, 6)[None, :, None]
    theta = np.arange(5)[None, None, :] * (2 * np.pi / 5)
    for k in range(3):
        length = rng.uniform(0.31, 1.95, (n, 1, 1))
        width = rng.uniform(0.14, 0.43, (n, 1, 1))
        angle = rng.uniform(-np.pi, np.pi, (n, 1, 1))
        taper = rng.uniform(0.44, 1.44, (n, 6, 5)) * np.sqrt(1.0 - 0.86 * t * t)
        x = length * t
        y = np.cos(theta) * width * taper
        z = np.sin(theta) * width * taper + width * (0.12 + 0.55 * t * t) + x * rng.uniform(-0.26, 0.26, (n, 1, 1))
        local = np.stack([x * np.cos(angle) - y * np.sin(angle), x * np.sin(angle) + y * np.cos(angle), z], -1)
        if k == 1:
            local += np.array([0.37, 0.19, 0.085])
        vertices = bits[:, 6:7, 0:1] + r * local
        kind = rng.choice(3, n, p=[0.09, 0.77, 0.14])
        for j, name in enumerate(["Cracked pepper", "Grated Parmesan", "Parsley"]):
            pieces = vertices[kind == j]
            geo(name, pieces, tubes(pieces.shape), mats[name], coll, False)


def capture(index, mats, coll, detail):
    path = ROOT / os.getenv("TAKE", "take2") / str(index)
    data = json.loads(path.with_suffix(".json").read_text())
    points = np.fromfile(path.with_suffix(".p"), "f").reshape(-1, 64, 4)
    num = points.shape[0] * 64
    film = np.fromfile(path.with_suffix(".film"), "u4")[num + 288**2 :][: num * 11].reshape(-1, 64, 11)
    verts, h = strands(points[:, :, :3], film, 16 if detail else 10, 4 if detail else 2)
    pasta = geo("Spaghetti • 300 strands", verts, tubes(verts.shape), mats["Pasta"], coll)
    atr = pasta.data.attributes.new("coating", "FLOAT", "POINT")
    atr.data.foreach_set("value", np.ascontiguousarray(h, dtype="f").ravel())
    pasta["Simulation step"] = data["steps"]
    # Texture coordinates in the unstretched material frame.
    st = np.empty_like(verts, dtype="f")
    st[..., 0] = np.arange(verts.shape[0])[:, None, None] * 0.19 + 0.0112 * np.cos(
        2 * np.pi * np.arange(verts.shape[2]) / verts.shape[2]
    )
    st[..., 1] = 0.0112 * np.sin(2 * np.pi * np.arange(verts.shape[2]) / verts.shape[2])
    st[..., 2] = np.linspace(0, 1.39, verts.shape[1])[:, None]
    pasta.data.attributes.new("rest", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", st.ravel())
    garnish(verts, mats, coll)
    pulp = np.fromfile(path.with_suffix(".mesh"), "f").reshape(-1, 4)[:, :3]
    # Adjacent surface-net faces store exactly the same corner positions.
    keys = np.ascontiguousarray(pulp).view("V12").ravel()
    _, unique, reverse = np.unique(keys, return_index=True, return_inverse=True)
    liquid = geo("Tomato • free surface", pulp[unique], reverse.reshape(-1, 4), mats["Sugo"], coll)
    smooth = liquid.modifiers.new("Soften lattice edges", "SMOOTH")
    smooth.factor = 0.65
    smooth.iterations = 2
    if detail:
        m = liquid.modifiers.new("Surface finish", "SUBSURF")
        m.levels = 1
        m.render_levels = 1
    food = np.fromfile(path.with_suffix(".i"), "f").reshape(-1, 20)
    pulp_texture(food[4 * data["meat"] :], mats, coll)
    chunks = minced(food[: 4 * data["meat"]])
    geo("Ragù • ground beef", chunks, tubes(chunks.shape), mats["Beef"], coll)
    return data


def cutlery(mat, coll):
    def ease(x, lo, hi):
        a = np.clip((x - lo) / (hi - lo), 0, 1)
        return a * a * (3 - 2 * a)

    parts = []
    faces = []
    off = 0
    for i in range(5):
        if i < 4:
            z = np.linspace(0, 39.2, 104)[:, None]
            sep = 5.18 + 0.55 * ease(z, 0, 39)
            cx = sep * (i - 1.5)
            w = 0.48 + 0.89 * ease(z, -2, 27) + 0.27 * ease(z, 21, 37)
            w = w + (0.5 * sep - w) * (1 - np.sqrt(np.maximum(0, 1 - (np.maximum(z - 36.8, 0) / 2.2) ** 2)))
            w *= np.sqrt(np.clip(z / 0.67, 0.001, 1))
        else:
            z = np.linspace(39, 194, 225)[:, None]
            cx = 0
            w = (10.32 - 7.4 * ease(z, 40, 68) + 5.38 * ease(z, 75, 181)) * np.sqrt(
                np.maximum(0.00001, 1 - (np.maximum(0, z - 184) / 10) ** 2)
            )
        a = np.arange(48)[None] * np.pi / 24
        c = np.cos(a)
        h = np.sin(a)
        x = cx + w * np.sign(c) * abs(c) ** 0.61
        bend = 2.96 * (np.maximum(0, 1 - z / 24) ** 2 - 1) + 6.9 * ease(z, 24, 76) - 1.95 * ease(z, 82, 179)
        cup = (0.009 * ease(z, 0, 30) * (1 - ease(z, 42, 69)) + 0.014 * ease(z, 61, 92)) * x * x
        thick = 0.36 + 0.46 * ease(z, 0, 31) + 0.73 * ease(z, 49, 77) - 0.30 * ease(z, 97, 177)
        thick *= np.sqrt(np.clip(np.minimum(z / 0.68, 194 - z), 0.0001, 1))
        y = bend + cup + thick * np.sign(h) * abs(h) ** 0.58
        points = np.stack((x, y, np.broadcast_to(z, x.shape)), axis=-1)
        parts.append(points.reshape(-1, 3))
        faces.append(tubes((1, *points.shape)) + off)
        off += parts[-1].shape[0]
    return geo("Fork • satin steel", np.concatenate(parts), np.concatenate(faces), mat, coll)


def pose(fork, d):
    fork.hide_render = d["tip"][3] != 1
    a, b = np.array(d["side"]), np.array(d["axis"])
    fork.matrix_world = Matrix(np.column_stack((a, np.cross(b, a), b)).tolist()).to_4x4()
    fork.location = np.array(d["tip"][:3]) * S
