from collections import defaultdict
from itertools import chain

import numpy as np
from scipy import sparse
import torch


def mesh_topology(faces: torch.Tensor):
    adjacent = defaultdict(list)
    for face_id, (a, b, c) in enumerate(faces.detach().cpu().tolist()):
        for first, second in ((a, b), (b, c), (c, a)):
            adjacent[tuple(sorted((first, second)))].append(face_id)
    if any(len(pair) > 2 for pair in adjacent.values()):
        raise ValueError("cloth edges must belong to at most two triangles")
    hinges = [(edge, pair) for edge, pair in adjacent.items() if len(pair) == 2]
    def indices(items):
        return torch.tensor(items, dtype=torch.long, device=faces.device).reshape(-1, 2)
    return indices(sorted(adjacent)), indices([p for _, p in hinges]), indices([e for e, _ in hinges])


def vertex_incidence(elements, vertices):
    """A Boolean row per element, with columns for its incident vertices."""
    counts = np.fromiter(map(len, elements), dtype=np.int64)
    rows = np.repeat(np.arange(len(elements)), counts)
    cols = np.fromiter(chain.from_iterable(elements), dtype=np.int64)
    return sparse.csr_matrix((np.ones(len(cols), dtype=bool), (rows, cols)),
                             shape=(len(elements), vertices))


def sparse_pair_keys(matrix):
    """Encode nonzero row/column pairs as sorted int64 keys."""
    matrix.eliminate_zeros()
    matrix.sort_indices()
    entries = matrix.tocoo()
    return torch.from_numpy(entries.row.astype(np.int64) * matrix.shape[1] + entries.col)


def contact_filter_keys(faces, edges, vertex_count, rings):
    face_vertices = vertex_incidence(faces.detach().cpu().tolist(), vertex_count)
    edge_vertices = vertex_incidence(edges.detach().cpu().tolist(), vertex_count)
    adjacent = edge_vertices.T @ edge_vertices
    near = sparse.eye(vertex_count, dtype=bool, format='csr')
    for _ in range(rings - 1):
        near = near @ adjacent
    vt = near @ face_vertices.T
    ee = edge_vertices @ near @ edge_vertices.T
    # Edges in faces incident to either endpoint bypass the ring filter.
    # Shared endpoints are rejected by the query.
    face_edges = face_vertices.astype(np.int8) @ edge_vertices.T
    face_edges.data = face_edges.data == 2
    face_edges.eliminate_zeros()
    exempt = edge_vertices @ face_vertices.T @ face_edges
    ee = ee.astype(np.int8) - ee.multiply(exempt)
    return tuple(sparse_pair_keys(matrix.tocsr()).to(faces.device) for matrix in (vt, ee))
