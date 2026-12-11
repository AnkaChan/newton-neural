"""Contact adjacency for explicitly sewn, separately indexed cloth panels.

Endpoint stitches identify a material vertex. A vertex-to-edge stitch inserts
a virtual vertex on that edge for adjacency purposes only. Positions, rest
metrics, triangle primitives, and sewing forces are not modified.
"""
from scipy import sparse

from .topology import sparse_pair_keys, vertex_incidence


def sewn_contact_filter_keys(faces, edges, vertex_count, rings, indices, ratios):
    values = _filters(
        faces.detach().cpu().numpy(), edges.detach().cpu().numpy(),
        int(vertex_count), int(rings),
        indices.detach().cpu().numpy(), ratios.detach().cpu().numpy())
    return tuple(value.to(faces.device) for value in values)


def _filters(faces, edges, nv, rings, stitches, ratios):
    parent = list(range(nv))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (i, j, k), r in zip(stitches, ratios):
        if r == 0 or r == 1:
            parent[find(i)] = find(j if r == 0 else k)
    groups = [find(i) for i in range(nv)]
    inserted = {}
    for (i, j, k), r in zip(stitches, ratios):
        if 0 < r < 1:
            key = tuple(sorted((groups[j], groups[k])))
            inserted.setdefault(key, set()).add(groups[i])

    edge_vertices = []
    neighbors = [set() for _ in range(nv)]
    for j, k in edges:
        gj, gk = groups[j], groups[k]
        vertices = {gj, gk} | inserted.get(tuple(sorted((gj, gk))), set())
        edge_vertices.append(vertices)
        for v in vertices:
            neighbors[v].update(vertices - {v})
    face_vertices = []
    for a, b, c in faces:
        ga, gb, gc = groups[a], groups[b], groups[c]
        vertices = {ga, gb, gc}
        for pair in ((ga, gb), (gb, gc), (gc, ga)):
            vertices.update(inserted.get(tuple(sorted(pair)), set()))
        face_vertices.append(vertices)
    adjacent = vertex_incidence(neighbors, nv)
    near = sparse.eye(nv, dtype=bool, format='csr')
    for _ in range(rings - 1):
        near = near + near @ adjacent
    face_vertices = vertex_incidence(face_vertices, nv)
    edge_vertices = vertex_incidence(edge_vertices, nv)
    vt = near[groups] @ face_vertices.T
    ee = edge_vertices @ near @ edge_vertices.T
    ee.setdiag(False)
    ff = sparse.triu(face_vertices @ near @ face_vertices.T, k=1, format='csr')
    return tuple(sparse_pair_keys(matrix) for matrix in (vt, ee, ff))
