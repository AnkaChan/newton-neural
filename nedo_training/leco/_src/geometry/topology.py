from collections import defaultdict
from itertools import chain

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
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


def tet_topology(tets, faces, edges, vertex_count):
    """Topology of tets that share the vertex array of the cloth `faces` and `edges`.

    Returns the tets, their boundary triangles and boundary edges, the edges of all elements (cloth and tet
    edges, sorted), and a default object per vertex: the cloth is one object and each connected tet body is
    one. The boundary triangles have the order and winding of Newton's TetMesh.compute_surface_triangles:
    outward for a tet of positive volume.
    """
    if tets.dtype not in (torch.int32, torch.int64) or tets.ndim != 2 or tets.shape[1] != 4 or not tets.numel():
        raise ValueError("tets must contain integer vertex indices [T, 4]")
    tets = tets.to(device=faces.device, dtype=torch.long).clone()
    if tets.min() < 0 or tets.max() >= vertex_count:
        raise ValueError("tet index outside the mesh")

    def unique_edges(cells):
        n = cells.shape[1]
        return torch.cat([cells[:, [i, j]] for i in range(n) for j in range(i + 1, n)]).sort(dim=1).values.unique(dim=0)

    boundary = tets[:, [[0, 2, 1], [1, 2, 3], [0, 1, 3], [0, 3, 2]]].reshape(-1, 3)
    _, inverse, counts = boundary.sort(dim=1).values.unique(dim=0, return_inverse=True, return_counts=True)
    boundary = boundary[counts[inverse] == 1]
    tet_edges = unique_edges(tets)
    first, second = tet_edges.cpu().numpy().T
    graph = sparse.coo_matrix((np.ones(len(first), dtype=bool), (first, second)), shape=(vertex_count, vertex_count))
    objects = torch.from_numpy(connected_components(graph, directed=False)[1].astype(np.int64))
    objects[faces.flatten().cpu()] = -1
    return tets, boundary, unique_edges(boundary), torch.cat((edges, tet_edges)).unique(dim=0), objects


def object_ranges(objects, vertex_count, elements):
    """Object of each vertex, numbered in vertex order; the vertices of an object must be consecutive."""
    objects = objects.to(device="cpu", dtype=torch.long)
    if objects.shape != (vertex_count,):
        raise ValueError("objects must give one object per vertex")
    change = objects[1:] != objects[:-1]
    if len(objects.unique()) != int(change.sum()) + 1:
        raise ValueError("the vertices of an object must be consecutive")
    objects = torch.cat((change.new_zeros(1, dtype=torch.long), change.cumsum(0)))
    if any((objects[cells.cpu()] != objects[cells[:, :1].cpu()]).any() for cells in elements):
        raise ValueError("an element must not join two objects")
    return objects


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
