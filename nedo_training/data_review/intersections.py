"""Count sampled triangle intersections without using the solver's candidate lists."""

import torch
import warp as wp


@wp.kernel(enable_backward=False)
def _count(
    points: wp.array[wp.vec3], faces: wp.array2d[wp.int32], other: wp.uint64, slot: int, counts: wp.array[wp.int64]
):
    i = wp.tid()
    a, b, c = faces[i, 0], faces[i, 1], faces[i, 2]
    p, q, r = points[a], points[b], points[c]
    mesh = wp.mesh_get(other)
    query = wp.mesh_query_aabb(other, wp.min(p, wp.min(q, r)), wp.max(p, wp.max(q, r)))
    j = int(0)
    total = int(0)
    while wp.mesh_query_aabb_next(query, j):
        if slot == 0 and j <= i:
            continue
        x, y, z = mesh.indices[3 * j], mesh.indices[3 * j + 1], mesh.indices[3 * j + 2]
        if slot == 0:
            if x == a or x == b or x == c or y == a or y == b or y == c or z == a or z == b or z == c:
                continue
        if wp.intersect_tri_tri(p, q, r, mesh.points[x], mesh.points[y], mesh.points[z]):
            total += 1
    wp.atomic_add(counts, slot, wp.int64(total))


def count_intersections(points, faces, body, body_faces):
    """Count nonadjacent self pairs once, and count body pairs separately."""
    if not len(faces):
        return 0, 0
    wp.init()
    device = wp.device_from_torch(points.device)
    scope = (
        wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(points.device)))
        if points.is_cuda
        else wp.ScopedDevice(device)
    )
    with scope:
        points = points.float().contiguous()
        faces = faces.int().contiguous()
        counts = torch.zeros(2, dtype=torch.int64, device=points.device)
        for slot, (vertices, triangles) in enumerate(((points, faces), (body, body_faces))):
            if not len(triangles):
                continue
            mesh = wp.Mesh(
                points=wp.from_torch(vertices.float().contiguous(), dtype=wp.vec3),
                indices=wp.from_torch(triangles.to(points.device, dtype=torch.int32).flatten()),
            )
            wp.launch(
                _count,
                len(faces),
                inputs=[
                    wp.from_torch(points, dtype=wp.vec3),
                    wp.from_torch(faces),
                    mesh.id,
                    slot,
                    wp.from_torch(counts),
                ],
                device=device,
            )
        return tuple(counts.tolist())
