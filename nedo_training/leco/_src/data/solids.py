"""Tetrahedral solids for the unit tests: a library of tet meshes and random convex blocks.

A solid is ``(vertices [N, 3] float64, tets [T, 4] int64)`` with positive tet volumes, centred at
the origin. The library meshes are unstructured. A random block is a box, an ellipsoid or a
cylinder: a lattice of six tets per cell with random cell counts, random grading along each axis
and jittered vertices, mapped to the shape.
"""

import math
from pathlib import Path

import numpy as np
import itertools

SHAPES = ("box", "ellipsoid", "cylinder")


def _orient(vertices, tets):
    """Give every tet a positive volume; return the tets and their volumes."""
    corners = vertices[tets]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
    tets = tets.copy()
    tets[volume < 0] = tets[volume < 0][:, [0, 2, 1, 3]]
    return tets, np.abs(volume)


def boundary(tets):
    """Boundary triangles [F, 3] (outward for positive tets) and the tet of each."""
    faces = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]])
    owner = np.tile(np.arange(len(tets)), 4)
    _, index, counts = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
    keep = index[counts == 1]
    return faces[keep], owner[keep]


def _closed(faces):
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    directed = set(map(tuple, edges.tolist()))
    return len(directed) == len(edges) and all((b, a) in directed for a, b in directed)


def mean_edge(vertices, tets):
    pairs = np.concatenate([tets[:, [a, b]] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))])
    return float(np.linalg.norm(vertices[pairs[:, 0]] - vertices[pairs[:, 1]], axis=-1).mean())


MEAN_EDGE = 0.008      # [m] smallest mean element edge: four contact radii
SMALL_EDGE = 0.003     # [m] smallest 1st-percentile element edge


def too_fine(vertices, tets, mean=MEAN_EDGE, small=SMALL_EDGE):
    """Factor by which a solid must grow so its elements stay larger than the contact distance.

    Contact has no rest exclusion: surface elements closer than the contact radius at rest push on
    each other from the first step. A value of at most one means the solid is coarse enough.
    """
    pairs = np.concatenate([tets[:, [a, b]] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))])
    pairs = np.unique(np.sort(pairs, 1), axis=0)
    length = np.linalg.norm(vertices[pairs[:, 0]] - vertices[pairs[:, 1]], axis=-1)
    return max(mean / float(length.mean()), small / float(np.percentile(length, 1)))


def max_degree(count, tets):
    """Largest number of element edges at one vertex."""
    pairs = np.concatenate([tets[:, [a, b]] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))])
    pairs = np.unique(np.sort(pairs, 1), axis=0)
    return int(np.bincount(pairs.ravel(), minlength=count).max())


def load_library(root, degree_limit=None):
    """The ``*.npz`` tet meshes of a folder (keys ``vertices``, ``tets``), scaled to a largest extent of 1.

    ``degree_limit`` drops the meshes with a vertex of more edges: the neighbour mean of the network is
    compiled for the largest vertex degree of a batch (as a power of two) and is about 15 times slower
    at 64 than at 32.
    """
    library = []
    for path in sorted(Path(root).glob("*.npz")):
        with np.load(path, allow_pickle=False) as raw:
            vertices, tets = raw["vertices"].astype(np.float64), raw["tets"].astype(np.int64)
        vertices = vertices - 0.5 * (vertices.min(0) + vertices.max(0))
        vertices /= (vertices.max(0) - vertices.min(0)).max()
        tets, volume = _orient(vertices, tets)
        if (volume > 0).all() and (degree_limit is None or max_degree(len(vertices), tets) <= degree_limit):
            library.append((path.stem, vertices, tets))
    return library


def _lattice(counts):
    """Unit cube [-1, 1]^3 with ``counts`` cells per axis, six tets per cell (Kuhn), conforming."""
    nodes = [n + 1 for n in counts]
    grid = np.stack(np.meshgrid(*(np.arange(n) for n in nodes), indexing="ij"), -1).reshape(-1, 3)
    cells = np.stack(np.meshgrid(*(np.arange(n) for n in counts), indexing="ij"), -1).reshape(-1, 3)
    tets = []
    for order in itertools.permutations(range(3)):
        corners = [cells]
        for axis in order:
            step = np.zeros(3, int)
            step[axis] = 1
            corners.append(corners[-1] + step)
        tets.append(np.stack([(c[:, 0] * nodes[1] + c[:, 1]) * nodes[2] + c[:, 2] for c in corners], -1))
    return grid, np.concatenate(tets), nodes


def random_block(rng, *, size, edge, shape=None):
    """A random convex block of largest extent ``size`` [m] with tets of about ``edge`` [m]."""
    shape = shape or SHAPES[int(rng.integers(len(SHAPES)))]
    half = 0.5 * size * np.array([1.0, rng.uniform(0.3, 1.0), rng.uniform(0.3, 1.0)])[rng.permutation(3)]
    if shape == "cylinder":
        half[2] = half[0]
    counts = [int(np.clip(round(2 * h / edge), 2, 14)) for h in half]
    grid, tets, nodes = _lattice(counts)
    jitter = 0.3
    for attempt in range(6):
        unit = []
        for axis, n in enumerate(nodes):                                          # graded spacing along each axis
            spacing = np.exp(rng.uniform(-0.35, 0.35, n - 1))
            unit.append(np.concatenate(([0.0], np.cumsum(spacing))) / spacing.sum() * 2 - 1)
        points = np.stack([unit[axis][grid[:, axis]] for axis in range(3)], -1)
        cell = np.array([2.0 / (n - 1) for n in nodes])
        on_surface = (grid == 0) | (grid == np.array(nodes) - 1)
        points += np.where(on_surface, 0.0, rng.uniform(-jitter, jitter, points.shape) * cell)   # stay on the faces
        if shape == "ellipsoid":                                                  # cube -> ball
            x, y, z = points.T
            points = np.stack((x * np.sqrt(1 - y * y / 2 - z * z / 2 + y * y * z * z / 3),
                               y * np.sqrt(1 - z * z / 2 - x * x / 2 + z * z * x * x / 3),
                               z * np.sqrt(1 - x * x / 2 - y * y / 2 + x * x * y * y / 3)), -1)
        elif shape == "cylinder":                                                 # square -> disc in x, z
            x, z = points[:, 0], points[:, 2]
            points = np.stack((x * np.sqrt(1 - z * z / 2), points[:, 1], z * np.sqrt(1 - x * x / 2)), -1)
        vertices = points * half
        corners = vertices[tets]
        volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
        fixed = tets.copy()
        fixed[volume < 0] = fixed[volume < 0][:, [0, 2, 1, 3]]
        # The Kuhn tets have one sign each; a sign change after the jitter is an inverted tet.
        reference = np.linalg.det((grid[tets][:, 1:] - grid[tets][:, :1]).astype(float))
        if (np.sign(volume) == np.sign(reference)).all() and (np.abs(volume) > 1e-3 * np.abs(volume).mean()).all():
            return vertices, fixed, shape
        jitter *= 0.6
    raise RuntimeError("no valid random block")


def random_solid(rng, library, *, size, max_vertices, max_size=0.45):
    """A solid of largest extent ``size``: a library mesh with random proportions, or a random block.

    The solid grows when its elements would be smaller than the contact distance (``too_fine``);
    a library mesh that would grow past ``max_size`` is not used.
    """
    fitting = [item for item in library if len(item[1]) <= max_vertices]
    if fitting and rng.uniform() < 0.6:
        for index in rng.permutation(len(fitting)):
            name, vertices, tets = fitting[int(index)]
            vertices = vertices * rng.uniform(0.6, 1.0, 3)
            vertices = vertices * size / (vertices.max(0) - vertices.min(0)).max()
            grow = too_fine(vertices, tets)
            if size * grow <= max_size:
                return vertices * max(grow, 1.0), tets, name
    cells = np.exp(rng.uniform(math.log(3), math.log(12)))                        # tets across the largest extent
    vertices, tets, shape = random_block(rng, size=size, edge=max(size / cells, MEAN_EDGE))
    return vertices * max(too_fine(vertices, tets), 1.0), tets, shape
