"""Sample the cloth against moving G1 meshes and solve compliant Coulomb contact."""

import numpy as np
import warp as wp
from arm import MESHES, geometry

RADIUS = 0.00085
N_LINKS = wp.constant(len(MESHES))
CAPACITY = wp.constant(4096)


@wp.struct
class Hit:
    ids: wp.vec3i
    bary: wp.vec3
    normal: wp.vec3
    rest: wp.vec3
    previous: wp.vec3
    area: float
    mesh: int
    gap: float
    force: wp.vec3
    delta: wp.vec3


@wp.func
def interpolate(x: wp.array[wp.vec3], ids: wp.vec3i, b: wp.vec3):
    return x[ids[0]] * b[0] + x[ids[1]] * b[1] + x[ids[2]] * b[2]


@wp.kernel
def detect(
    x0: wp.array[wp.vec3],
    x: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    weights: wp.array[wp.vec3],
    meshes: wp.array[wp.uint64],
    bounds: wp.array[wp.vec3],
    poses: wp.array2d[wp.transform],
    sub: int,
    hits: wp.array[Hit],
    count: wp.array[int],
    band: float,
):
    f, j, k = wp.tid()
    ids = faces[f]
    pose = poses[sub + 1, j]
    inv = wp.transform_inverse(pose)
    a = wp.transform_point(inv, x[ids[0]])
    b = wp.transform_point(inv, x[ids[1]])
    c = wp.transform_point(inv, x[ids[2]])
    for axis in range(3):
        if (
            wp.min(a[axis], wp.min(b[axis], c[axis])) > bounds[2 * j + 1][axis]
            or wp.max(a[axis], wp.max(b[axis], c[axis])) < bounds[2 * j][axis]
        ):
            return
    mesh = meshes[j]
    w = weights[k]
    local = w[0] * a + w[1] * b + w[2] * c
    query = wp.mesh_query_point_no_sign(mesh, local, 0.0035)
    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        out = wp.mesh_eval_face_normal(mesh, query.face)
        diff = local - closest
        # A nearest face can point away from an exterior sample at a sharp edge.
        # Check the mesh winding before treating a sample as interior.
        sign = float(1.0)
        if wp.dot(diff, out) <= 0.0:
            signed = wp.mesh_query_point_sign_winding_number(mesh, local, 0.0035)
            sign = signed.sign
        n = sign * wp.normalize(diff)
        if wp.length_sq(diff) < 1.0e-16:
            n = out
        h = Hit()
        h.ids = ids
        h.bary = w
        h.normal = wp.transform_vector(pose, n)
        h.previous = wp.vec3(0.0)
        h.area = 1.0
        for axis in range(3):
            if w[axis] == 0.0:
                h.area = 0.5
            if w[axis] == 1.0:
                h.area = 1.0 / 6.0
                break
        # Map the previous sample into the new pose, with no persistent tangent anchor.
        h.rest = wp.transform_point(
            pose, wp.transform_point(wp.transform_inverse(poses[sub, j]), interpolate(x0, ids, w))
        )
        h.mesh = j
        h.force = wp.vec3(0.0)
        h.gap = sign * wp.length(diff)
        if h.gap > band:
            return
        h.rest = interpolate(x, ids, w) - h.rest
        slot = wp.atomic_add(count, 0, 1)
        if slot < CAPACITY:
            hits[slot] = h


@wp.func
def project(
    force: wp.vec3, n: wp.vec3, gap: float, travel: wp.vec3, inv_k: float, compliance: float, mu: float, radius: float
):
    fn = wp.dot(force, n)
    normal = wp.max(0.0, (inv_k * fn - gap) / (inv_k + compliance))
    # Limit compression to 58 percent of the contact layer.
    normal = wp.max(normal, fn - (gap + 0.58 * radius) / inv_k)
    trial = force - fn * n - (travel - wp.dot(travel, n) * n) / inv_k
    friction = wp.min(mu * normal, wp.length(trial)) * wp.normalize(trial)
    return n * normal + friction


@wp.kernel
def accumulate_weights(hits: wp.array[Hit], count: wp.array[int], weights: wp.array[float]):
    i = wp.tid()
    if i < count[0]:
        h = hits[i]
        for a in range(3):
            wp.atomic_add(weights, h.ids[a], h.bary[a])


@wp.kernel
def resolve(
    hits: wp.array[Hit],
    count: wp.array[int],
    x: wp.array[wp.vec3],
    mass: wp.array[float],
    dt: float,
    mu: float,
    compliance: float,
    weights: wp.array[float],
    radius: float,
    accel: float,
):
    i = wp.tid()
    if i >= count[0]:
        return
    h = hits[i]
    sample = interpolate(x, h.ids, h.bary)
    gap = wp.dot(sample, h.normal) + h.gap - radius
    # Row sum of the contact-space inverse mass bounds the coupled Jacobi update.
    inv_k = float(0.0)
    for a in range(3):
        j = h.ids[a]
        inv_k += dt * dt * h.bary[a] * weights[j] / mass[j]
    projected = project(h.force, h.normal, gap, sample + h.rest, inv_k, compliance / h.area, mu, radius)
    updated = projected + accel * (projected - h.previous)
    h.previous = projected
    h.delta = updated - h.force
    h.force = updated
    hits[i] = h


@wp.kernel
def apply_delta(hits: wp.array[Hit], count: wp.array[int], x: wp.array[wp.vec3], mass: wp.array[float], dt: float):
    i = wp.tid()
    if i < count[0]:
        h = hits[i]
        for a in range(3):
            j = h.ids[a]
            dv = h.delta * (h.bary[a] * dt / mass[j])
            wp.atomic_add(x, j, dv * dt)


@wp.kernel
def integrate(x: wp.array[wp.vec3], v: wp.array[wp.vec3], delta: wp.array[wp.vec3], dt: float):
    i = wp.tid()
    x[i] = x[i] + delta[i]
    v[i] = v[i] + delta[i] / dt


@wp.kernel
def reactions(
    hits: wp.array[Hit],
    count: wp.array[int],
    x: wp.array[wp.vec3],
    poses: wp.array2d[wp.transform],
    sub: int,
    wrench: wp.array[wp.vec3],
    stats: wp.array2d[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    h = hits[i]
    j = h.mesh
    row = sub * 2 * N_LINKS + j
    if count[0] > CAPACITY:
        stats[row, 4] = 1.0
    p = interpolate(x, h.ids, h.bary)
    wp.atomic_add(wrench, 2 * j, -h.force)
    wp.atomic_add(wrench, 2 * j + 1, wp.cross(p - wp.transform_get_translation(poses[sub + 1, j]), -h.force))
    fn = wp.dot(h.normal, h.force)
    if fn > 0.000001:
        ft = wp.length(h.force - fn * h.normal)
        wp.atomic_add(stats, row, 0, fn)
        wp.atomic_add(stats, row, 1, ft)
        wp.atomic_add(stats, row, 2, 1.0)
        wp.atomic_max(stats, row, 3, ft / fn)


def quadrature(n):
    # Include the boundaries. A corner has one incident subtriangle, an edge
    # sample three and an interior sample six. Weight their pressure accordingly.
    return np.array([(a, b, n - a - b) for a in range(n + 1) for b in range(n + 1 - a)], dtype="f") / n


class FingerContact:
    def __init__(self, arm, triangles, dt, mu, spacing, subdivision=6, stiffness=3.0e8, iterations=60, radius=0.00145):
        self.radius = radius
        self.sums = wp.zeros(int(triangles.max()) + 1, dtype=float)
        self.dx = wp.zeros(len(self.sums), dtype=wp.vec3)
        self.dt = dt
        self.mu = mu
        self.iterations = iterations
        self.meshes = []
        bounds = []
        for geom in arm.geoms:
            points, faces = geometry(arm.model, geom)
            self.meshes.append(
                wp.Mesh(
                    wp.array(points, dtype=wp.vec3), wp.array(faces.flatten(), dtype=int), support_winding_number=True
                )
            )
            bounds.extend([points.min(0) - 0.0035, points.max(0) + 0.0035])
        self.bounds = wp.array(bounds, dtype=wp.vec3)
        self.mesh_ids = wp.array([mesh.id for mesh in self.meshes], dtype=wp.uint64)
        self.poses = wp.empty((3, len(arm.geoms)), dtype=wp.transform)
        self.faces = wp.array(triangles, dtype=wp.vec3i)
        self.weights = wp.array(quadrature(subdivision), dtype=wp.vec3)
        self.compliance = 2 * subdivision**2 / (stiffness * spacing**2)
        self.hits = wp.empty(CAPACITY, dtype=Hit)
        self.count = wp.zeros(1, dtype=int)
        self.wrench = wp.zeros(2 * len(arm.geoms), dtype=wp.vec3)
        self.stats = wp.zeros((2 * len(arm.geoms), 5), dtype=float)
        self.prev = arm.poses()
        self.move(self.prev)

    def move(self, now):
        mid = (self.prev + now) * 0.5
        a = self.prev[:, 3:]
        b = now[:, 3:]
        q = a + b * np.where(np.sum(a * b, axis=1, keepdims=True) < 0, -1.0, 1.0)
        mid[:, 3:] = q / np.linalg.norm(q, axis=1, keepdims=True)
        poses = np.array([self.prev, mid, now], dtype="f")
        self.poses.assign(poses)
        self.prev = now
        return poses[1:]

    def step(self, old, new, mass, sub):
        self.solve(old, new, mass, sub, self.radius, self.compliance, self.iterations, 0.0035)
        # Re-evaluate the closest triangles after the compliant solve. Apply
        # unilateral contact at the compressed thickness, using the same
        # Coulomb cone and reaction path as the first pass.
        self.solve(old, new, mass, sub, 0.42 * self.radius, 0.0, 40, 0.7 * self.radius)

    def solve(self, old, new, mass, sub, radius, compliance, iterations, band):
        self.count.zero_()
        wp.launch(
            detect,
            (len(self.faces), len(self.meshes), len(self.weights)),
            [
                old,
                new.particle_q,
                self.faces,
                self.weights,
                self.mesh_ids,
                self.bounds,
                self.poses,
                sub,
                self.hits,
                self.count,
                band,
            ],
        )
        self.sums.zero_()
        self.dx.zero_()
        wp.launch(accumulate_weights, CAPACITY, [self.hits, self.count, self.sums])
        for it in range(iterations):
            wp.launch(
                resolve,
                CAPACITY,
                [
                    self.hits,
                    self.count,
                    self.dx,
                    mass,
                    self.dt,
                    self.mu,
                    compliance,
                    self.sums,
                    radius,
                    0.8 if it < iterations - 3 else 0.0,
                ],
            )
            wp.launch(apply_delta, CAPACITY, [self.hits, self.count, self.dx, mass, self.dt])
        wp.launch(integrate, len(self.dx), [new.particle_q, new.particle_qd, self.dx, self.dt])
        wp.launch(
            reactions, CAPACITY, [self.hits, self.count, new.particle_q, self.poses, sub, self.wrench, self.stats]
        )
