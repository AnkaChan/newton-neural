import torch
import warp as wp

from .collision_kernels import _from_torch, _warp_stream
from ..sim.contacts import BodyContact


def _components(faces):
    triangles = faces.detach().cpu().tolist()
    parent = list(range(max(max(face) for face in triangles) + 1))

    def root(vertex):
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    for a, b, c in triangles:
        parent[root(b)] = root(a)
        parent[root(c)] = root(a)
    groups = {}
    for face in triangles:
        groups.setdefault(root(face[0]), []).append(face)
    return [torch.tensor(group, device=faces.device, dtype=torch.int64) for group in groups.values()]


@wp.struct
class BodyShape:
    mesh: wp.uint64
    faces: wp.array2d[wp.int64]


@wp.func
def _triangle_projection(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    ab, ac, ap = b - a, c - a, p - a
    cross = wp.cross(ab, ac)
    area_squared = wp.length_sq(cross)
    if area_squared > wp.float64(0.0):
        v = wp.dot(wp.cross(ap, ac), cross) / area_squared
        w = wp.dot(wp.cross(ab, ap), cross) / area_squared
        if v >= wp.float64(0.0) and w >= wp.float64(0.0) and v + w <= wp.float64(1.0):
            # An interior projection is perpendicular to the triangle plane.
            relative = cross * (wp.dot(ap, cross) / area_squared)
            return relative, wp.vec3d(wp.float64(1.0) - v - w, v, w), cross

    relative, weights = ap, wp.vec3d(1.0, 0.0, 0.0)
    best = wp.length_sq(relative)
    for edge in range(3):
        start, end, i, j = a, b, int(0), int(1)
        if edge == 1:
            start, end, i, j = b, c, 1, 2
        elif edge == 2:
            start, end, i, j = c, a, 2, 0
        direction, offset = end - start, p - start
        squared = wp.length_sq(direction)
        t = wp.float64(0.0)
        if squared > wp.float64(0.0):
            t = wp.clamp(wp.dot(offset, direction) / squared, wp.float64(0.0), wp.float64(1.0))
        delta = offset - t * direction
        distance = wp.length_sq(delta)
        if distance < best:
            best, relative = distance, delta
            weights = wp.vec3d(0.0)
            weights[i] = wp.float64(1.0) - t
            weights[j] = t
    return relative, weights, cross


@wp.func
def _contact(point: wp.vec3, current: wp.array[wp.vec3], next: wp.array[wp.vec3],
             faces: wp.array2d[wp.int64], mesh: wp.uint64):
    result = wp.mesh_query_point_sign_parity(mesh, point, 1.0e8)
    face = result.face
    a, b, c = faces[face, 0], faces[face, 1], faces[face, 2]
    # Recompute on the selected face: FP32 barycentrics cannot resolve normals
    # near the surface. Only this local geometry uses double precision.
    relative, bary, cross = _triangle_projection(wp.vec3d(point), wp.vec3d(next[a]),
                                                wp.vec3d(next[b]), wp.vec3d(next[c]))
    weights = wp.vec3(bary)
    closest = wp.vec3(wp.vec3d(point) - relative)
    # Interpolate motion directly to preserve small surface displacements.
    motion = ((next[a] - current[a]) * weights[0] + (next[b] - current[b]) * weights[1]) + (next[c] - current[c]) * weights[2]
    length = wp.length(relative)
    normal = wp.normalize(cross)
    if length > wp.float64(1.0e-9):
        normal = wp.float64(result.sign) * relative / length
    clearance = result.sign * float(length)
    return closest, motion, wp.int64(face), weights, wp.vec3(normal), clearance


@wp.kernel
def _closest(candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
             faces: wp.array2d[wp.int64], mesh: wp.uint64,
             points: wp.array[wp.vec3], motion: wp.array[wp.vec3], ids: wp.array[wp.int64],
             bary: wp.array[wp.vec3], normals: wp.array[wp.vec3], clearance: wp.array[float]):
    i = wp.tid()
    p, d, face, weights, n, gap = _contact(candidate[i], current, next, faces, mesh)
    points[i] = p
    motion[i] = d
    ids[i] = face
    bary[i] = weights
    normals[i] = n
    clearance[i] = gap


@wp.kernel
def _closest_batch(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3], next: wp.array2d[wp.vec3],
                   faces: wp.array2d[wp.int64], meshes: wp.array[wp.uint64],
                   points: wp.array2d[wp.vec3], motion: wp.array2d[wp.vec3], ids: wp.array2d[wp.int64],
                   bary: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], clearance: wp.array2d[float]):
    row, i = wp.tid()
    p, d, face, weights, n, gap = _contact(candidate[row, i], current[row], next[row], faces, meshes[row])
    points[row, i] = p
    motion[row, i] = d
    ids[row, i] = face
    bary[row, i] = weights
    normals[row, i] = n
    clearance[row, i] = gap


@wp.kernel
def _component_contacts(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3],
                        next: wp.array2d[wp.vec3], shapes: wp.array[BodyShape], shape_count: int,
                        points: wp.array3d[wp.vec3], motion: wp.array3d[wp.vec3],
                        normals: wp.array3d[wp.vec3]):
    row, i, component = wp.tid()
    shape = shapes[row * shape_count + component]
    p, d, face, weights, n, gap = _contact(candidate[row, i], current[row], next[row],
                                          shape.faces, shape.mesh)
    points[row, i, component] = p
    motion[row, i, component] = d
    normals[row, i, component] = n


def _outputs(candidate):
    vectors = [torch.empty_like(candidate) for _ in range(4)]
    points, motion, bary, normals = vectors
    ids = torch.empty(candidate.shape[:-1], dtype=torch.int64, device=candidate.device)
    clearance = candidate.new_empty(candidate.shape[:-1])
    tensors = (points, motion, ids, bary, normals, clearance)
    arrays = [_from_torch(tensor, dtype=wp.vec3 if tensor.ndim == candidate.ndim else None) for tensor in tensors]
    return tensors, arrays


class BodyContactQuery:
    """Keep a nearest surface query and separate contacts for closed mesh components."""

    def __init__(self, faces):
        self.faces = faces.long().contiguous().clone()
        self.indices = self.faces.flatten().int().contiguous()
        self.components = _components(self.faces)
        self.component_indices = [part.flatten().int().contiguous() for part in self.components]
        self.component_meshes = []
        self.shapes = []
        self.mesh = None
        self.points = None

    def refit(self, body):
        if self.mesh is None:
            self.points = body.contiguous().clone()
            self.mesh = wp.Mesh(points=_from_torch(self.points, dtype=wp.vec3), indices=_from_torch(self.indices))
            if len(self.components) > 1:
                for faces, indices in zip(self.components, self.component_indices):
                    mesh = wp.Mesh(points=_from_torch(self.points, dtype=wp.vec3), indices=_from_torch(indices))
                    self.component_meshes.append(mesh)
                    shape = BodyShape()
                    shape.mesh, shape.faces = mesh.id, _from_torch(faces)
                    self.shapes.append(shape)
                self.shape_array = wp.array(self.shapes, dtype=BodyShape, device=self.mesh.device)
        else:
            self.points.copy_(body)
            self.mesh.refit()
            for mesh in self.component_meshes:
                mesh.refit()
        return self.mesh.id

    @torch.no_grad()
    def query(self, candidate, body_next, body_current=None):
        if body_current is None:
            body_current = body_next
        wp.init()
        with wp.ScopedStream(_warp_stream(candidate.device)):
            mesh = self.refit(body_next)
            tensors, outputs = _outputs(candidate)
            wp.launch(_closest, len(candidate), inputs=[
                _from_torch(candidate, dtype=wp.vec3), _from_torch(body_current, dtype=wp.vec3),
                _from_torch(body_next, dtype=wp.vec3), _from_torch(self.faces), wp.uint64(mesh)], outputs=outputs,
                device=wp.device_from_torch(candidate.device))
            if len(self.components) == 1:
                return BodyContact.single(*tensors)
            collisions = _query_components(candidate[None], body_next[None], body_current[None],
                                            self.shape_array, len(self.components))
        return BodyContact(*tensors, *(tensor[0] for tensor in collisions))


def _query_components(candidate, body_next, body_current, shapes, shape_count):
    tensors = [candidate.new_empty((*candidate.shape[:2], shape_count, 3)) for _ in range(3)]
    wp.launch(_component_contacts, (*candidate.shape[:2], shape_count), inputs=[
        _from_torch(candidate, dtype=wp.vec3), _from_torch(body_current, dtype=wp.vec3),
        _from_torch(body_next, dtype=wp.vec3), shapes, shape_count],
        outputs=[_from_torch(tensor, dtype=wp.vec3) for tensor in tensors],
        device=wp.device_from_torch(candidate.device))
    return tensors


@torch.no_grad()
def query_body_batch(queries, candidate, body_next, body_current):
    wp.init()
    with wp.ScopedStream(_warp_stream(candidate.device), sync_enter=False, sync_exit=False):
        ids = [query.refit(body_next[row]) for row, query in enumerate(queries)]
        meshes = torch.tensor(ids, dtype=torch.int64).to(candidate.device, non_blocking=True)
        tensors, outputs = _outputs(candidate)
        wp.launch(_closest_batch, candidate.shape[:2], inputs=[
            _from_torch(candidate, dtype=wp.vec3), _from_torch(body_current, dtype=wp.vec3),
            _from_torch(body_next, dtype=wp.vec3), _from_torch(queries[0].faces),
            _from_torch(meshes, dtype=wp.uint64)], outputs=outputs)
        shape_count = len(queries[0].components)
        if shape_count == 1:
            return [BodyContact.single(*(tensor[row] for tensor in tensors)) for row in range(len(candidate))]
        shapes = wp.array([shape for query in queries for shape in query.shapes],
                          dtype=BodyShape, device=str(candidate.device))
        collisions = _query_components(candidate, body_next, body_current, shapes, shape_count)
    return [BodyContact(*(tensor[row] for tensor in (*tensors, *collisions))) for row in range(len(candidate))]
