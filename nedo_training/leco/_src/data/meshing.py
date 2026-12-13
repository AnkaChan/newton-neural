"""Random flat cloth pieces: a random outline with an irregular, graded triangulation.

A piece is never a regular grid. Its outline is a random shape, its vertices are a blue-noise
sample whose spacing follows a random size field, and its triangles are the Delaunay
triangulation of that sample.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

OUTLINES = ("blob", "ellipse", "polygon", "strip", "rectangle")


@dataclass
class Piece:
    """A flat triangle mesh in its own plane (z = 0)."""

    vertices: np.ndarray        # [N, 2] float64, metres
    faces: np.ndarray           # [F, 3] int64, counter-clockwise
    boundary: np.ndarray        # [B] vertex ids of the outline, in order
    outline: str

    @property
    def mean_edge(self):
        edges = np.concatenate((self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]))
        return float(np.linalg.norm(self.vertices[edges[:, 0]] - self.vertices[edges[:, 1]], axis=-1).mean())


def _outline(rng, kind, size):
    """Counter-clockwise polygon [K, 2] of about ``size`` metres across."""
    if kind == "blob":                                   # star-shaped, a few random harmonics
        angles = np.linspace(0, 2 * math.pi, 96, endpoint=False)
        radius = np.ones_like(angles)
        for harmonic in range(2, 6):
            radius += rng.uniform(0, 0.22 / (harmonic - 1)) * np.cos(harmonic * angles + rng.uniform(0, 2 * math.pi))
        radius *= 0.5 * size / radius.max()
        stretch = rng.uniform(0.6, 1.0)
        points = np.stack((radius * np.cos(angles), stretch * radius * np.sin(angles)), -1)
    elif kind == "ellipse":
        angles = np.linspace(0, 2 * math.pi, 96, endpoint=False)
        points = 0.5 * size * np.stack((np.cos(angles), rng.uniform(0.35, 1.0) * np.sin(angles)), -1)
    elif kind == "polygon":                              # convex, 3 to 7 corners
        corners = int(rng.integers(3, 8))
        angles = np.sort(rng.uniform(0, 2 * math.pi, corners) * 0.35 + np.linspace(0, 2 * math.pi, corners, endpoint=False))
        points = 0.5 * size * np.stack((np.cos(angles), rng.uniform(0.6, 1.0) * np.sin(angles)), -1)
    else:                                                # strip or rectangle, with a random skew
        aspect = rng.uniform(0.12, 0.3) if kind == "strip" else rng.uniform(0.45, 1.0)
        half = 0.5 * size * np.array([1.0, aspect])
        skew = rng.uniform(-0.25, 0.25) * half[1]
        points = np.array([[-half[0] - skew, -half[1]], [half[0] - skew, -half[1]], [half[0] + skew, half[1]], [-half[0] + skew, half[1]]])
    angle = rng.uniform(0, 2 * math.pi)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return points @ rotation.T


def _size_field(rng, size, edge, contrast):
    """Target edge length as a function of the position: ``edge`` times a smooth random factor."""
    waves = [(rng.normal(size=2) * rng.uniform(1.0, 3.5) / size, rng.uniform(0, 2 * math.pi)) for _ in range(3)]
    amplitude = math.log(contrast) / 2

    def field(points):
        noise = sum(np.sin(points @ vector + phase) for vector, phase in waves) / len(waves)
        return edge * np.exp(amplitude * noise)

    return field


def _inside(polygon, points):
    """Even-odd test of points [N, 2] against a closed polygon [K, 2]."""
    start, end = polygon, np.roll(polygon, -1, axis=0)
    x, y = points[:, None, 0], points[:, None, 1]
    crosses = (start[None, :, 1] > y) != (end[None, :, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = start[None, :, 0] + (y - start[None, :, 1]) * (end[None, :, 0] - start[None, :, 0]) / (end[None, :, 1] - start[None, :, 1])
    return ((crosses & (x < at)).sum(1) % 2).astype(bool)


def _boundary_distance(polygon, points):
    start, end = polygon, np.roll(polygon, -1, axis=0)
    direction = end - start
    offset = points[:, None] - start[None]
    t = np.clip((offset * direction[None]).sum(-1) / (direction * direction).sum(-1)[None], 0, 1)
    return np.linalg.norm(offset - t[..., None] * direction[None], axis=-1).min(1)


def _resample(polygon, field):
    """Points along the closed polygon with a spacing that follows the size field."""
    closed = np.concatenate((polygon, polygon[:1]))
    length = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=-1))))
    fine = np.linspace(0, length[-1], 4000, endpoint=False)
    points = np.stack([np.interp(fine, length, closed[:, k]) for k in range(2)], -1)
    # Arc length measured in units of the local target edge.
    units = np.cumsum((length[-1] / len(fine)) / field(points))
    count = max(8, int(round(units[-1])))
    marks = np.linspace(0, units[-1], count, endpoint=False)
    index = np.clip(np.searchsorted(units, marks), 0, len(points) - 1)
    return points[index]


def _thin(points, radius, priority):
    """Blue-noise subset: drop every point that has a neighbour of higher priority within its radius."""
    keep = np.ones(len(points), bool)
    tree = cKDTree(points)
    pairs = tree.query_pairs(float(radius.max()), output_type="ndarray")
    if len(pairs):
        distance = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=-1)
        pairs = pairs[distance < np.minimum(radius[pairs[:, 0]], radius[pairs[:, 1]])]
    alive = np.ones(len(points), bool)
    decided = np.zeros(len(points), bool)
    for _ in range(64):                                  # rounds of a parallel maximal independent set
        if not len(pairs):
            break
        a, b = pairs[:, 0], pairs[:, 1]
        best = priority.copy()
        np.maximum.at(best, a, priority[b])
        np.maximum.at(best, b, priority[a])
        winners = alive & ~decided & (best == priority)
        decided |= winners
        loses = np.zeros(len(points), bool)
        loses[a[winners[b]]] = True
        loses[b[winners[a]]] = True
        loses &= ~winners
        alive &= ~loses
        keep &= ~loses
        pairs = pairs[alive[a] & alive[b] & ~(decided[a] & decided[b])]
    return keep


def random_piece(rng, *, size=None, edge=None, contrast=None, outline=None, max_vertices=6000):
    """One random cloth piece.

    ``size`` is the largest extent [m], ``edge`` the typical edge length [m], ``contrast`` the
    ratio of the largest to the smallest target edge inside the piece (1 is uniform).
    """
    size = rng.uniform(0.15, 0.6) if size is None else size
    edge = math.exp(rng.uniform(math.log(0.006), math.log(0.03))) if edge is None else edge
    contrast = rng.uniform(1.0, 3.0) if contrast is None else contrast
    outline = OUTLINES[int(rng.integers(len(OUTLINES)))] if outline is None else outline
    for attempt in range(12):
        polygon = _outline(rng, outline, size)
        area = 0.5 * abs(np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1) - np.roll(polygon[:, 0], -1) * polygon[:, 1]))
        edge_here = max(edge, math.sqrt(area / (0.43 * max_vertices)))          # keep the vertex count bounded
        field = _size_field(rng, size, edge_here, contrast)
        border = _resample(polygon, field)
        low, high = polygon.min(0), polygon.max(0)
        candidates = rng.uniform(low, high, (int(8 * (high - low).prod() / (edge_here / math.sqrt(contrast)) ** 2), 2))
        candidates = candidates[_inside(polygon, candidates)]
        target = field(candidates)
        candidates = candidates[_boundary_distance(polygon, candidates) > 0.6 * target]
        if len(candidates) < 4:                           # the piece is too narrow for this edge length
            edge *= 0.7
            continue
        target = field(candidates)
        # Denser where the target edge is small: accept with probability (smallest / local)^2.
        accept = rng.uniform(size=len(candidates)) < (target.min() / target) ** 2
        candidates, target = candidates[accept], target[accept]
        points = np.concatenate((border, candidates))
        radius = np.concatenate((np.zeros(len(border)), 0.8 * target))
        priority = np.concatenate((np.full(len(border), 2.0), rng.uniform(size=len(candidates))))
        radius[:len(border)] = 0.6 * field(border)
        keep = _thin(points, radius, priority)
        keep[:len(border)] = True
        points = points[keep]
        fixed = len(border)
        try:
            for _ in range(4):                                # Laplacian smoothing of the interior
                faces = _triangles(points, polygon)
                neighbours = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]], faces[:, [1, 0]], faces[:, [2, 1]], faces[:, [0, 2]]))
                total = np.zeros_like(points)
                degree = np.zeros(len(points))
                np.add.at(total, neighbours[:, 0], points[neighbours[:, 1]])
                np.add.at(degree, neighbours[:, 0], 1)
                moved = total / np.maximum(degree, 1)[:, None]
                points[fixed:] = 0.5 * points[fixed:] + 0.5 * moved[fixed:]
            faces = _triangles(points, polygon)
        except QhullError:
            edge *= 0.7
            continue
        piece = _clean(points, faces, fixed, outline)
        if piece is not None:
            return piece
        edge *= 0.85                                     # a finer mesh is more likely to be valid
    raise RuntimeError("no valid random cloth piece after 12 attempts")


def _triangles(points, polygon):
    faces = Delaunay(points).simplices.astype(np.int64)
    a, b, c = (points[faces[:, k]] for k in range(3))
    signed = 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    faces[signed < 0] = faces[signed < 0][:, [0, 2, 1]]
    keep = _inside(polygon, (a + b + c) / 3) & (np.abs(signed) > 1e-12)
    return faces[keep]


def _clean(points, faces, border_count, outline):
    """Reject a mesh that is not one manifold disc of acceptable triangle quality."""
    if len(faces) < 8:
        return None
    used = np.zeros(len(points), bool)
    used[faces] = True
    if not used.all():
        return None
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), 1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    if counts.max() > 2:
        return None
    # One connected component.
    parent = np.arange(len(points))
    for _ in range(64):
        low = np.minimum(parent[unique[:, 0]], parent[unique[:, 1]])
        before = parent.copy()
        np.minimum.at(parent, unique[:, 0], low)
        np.minimum.at(parent, unique[:, 1], low)
        parent = parent[parent]
        if (parent == before).all():
            break
    if len(np.unique(parent)) != 1:
        return None
    # Euler characteristic of a disc.
    if len(points) - len(unique) + len(faces) != 1:
        return None
    a, b, c = (points[faces[:, k]] for k in range(3))
    sides = np.stack((np.linalg.norm(b - c, axis=-1), np.linalg.norm(c - a, axis=-1), np.linalg.norm(a - b, axis=-1)), -1)
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    smallest_angle = np.arcsin(np.clip(2 * area / (np.sort(sides, -1)[:, 1] * np.sort(sides, -1)[:, 2]), 0, 1))
    if np.degrees(smallest_angle.min()) < 8:
        return None
    boundary_edges = unique[counts == 1]
    order = _loop(boundary_edges)
    if order is None:
        return None
    return Piece(points - points.mean(0), faces, order, outline)


def _loop(edges):
    """Order the boundary edges into one loop of vertex ids, or None."""
    following = {}
    for a, b in edges.tolist():
        following.setdefault(a, []).append(b)
        following.setdefault(b, []).append(a)
    if any(len(v) != 2 for v in following.values()):
        return None
    start = int(edges[0, 0])
    loop, previous, current = [start], None, start
    while True:
        a, b = following[current]
        step = a if a != previous else b
        if step == start:
            break
        loop.append(step)
        previous, current = current, step
        if len(loop) > len(following):
            return None
    return np.asarray(loop) if len(loop) == len(following) else None
