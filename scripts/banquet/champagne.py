"""Couple a weakly compressible Warp SPH fluid to the moving, open coupe bowls."""

import math

import numpy as np
import warp as wp
from warp.examples.core.example_sph import compute_density

SPACING = 0.007
H = 2.0 * SPACING
MASS = 1000.0 * SPACING**3
SUB = 1
GRAD = 45.0 * MASS / (math.pi * H**6)
NORM = 315.0 * MASS / (64.0 * math.pi * H**9)


@wp.kernel
def acceleration(
    grid: wp.uint64, x: wp.array[wp.vec3], v: wp.array[wp.vec3], rho: wp.array[float], acc: wp.array[wp.vec3]
):
    i = wp.tid()
    a = wp.vec3(0.0, 0.0, -9.81)
    pi = 8.0 * wp.max(0.0, rho[i] - 970.0) / (rho[i] * rho[i])
    for j in wp.hash_grid_query(grid, x[i], H):
        d = x[i] - x[j]
        r = wp.length(d)
        if r < H and r > 1.0e-7:
            pj = 8.0 * wp.max(0.0, rho[j] - 970.0) / (rho[j] * rho[j])
            a += GRAD * (H - r) * ((pi + pj) * (H - r) * d / r + 0.28 * (v[j] - v[i]) / (rho[i] * rho[j]))
    acc[i] = a


@wp.kernel
def move(
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    acc: wp.array[wp.vec3],
    poses: wp.array[wp.transform],
    twists: wp.array[wp.spatial_vector],
    force: wp.array[wp.spatial_vector],
    inside: wp.array[int],
    dt: float,
    sub: float,
):
    i = wp.tid()
    dv = v[i] + acc[i] * dt
    p = x[i] + dv * dt
    b = inside[i]
    if b >= 0:
        q = wp.transform_get_rotation(poses[b])
        o = wp.transform_get_translation(poses[b])
        w = wp.spatial_bottom(twists[b])
        com = o + wp.quat_rotate(q, wp.vec3(0.0, 0.0, 0.068))
        wall = wp.spatial_top(twists[b]) + wp.cross(w, p - com)
        u = wp.quat_rotate_inv(q, p - o - wall * (dt * (sub + 1.0)))
        if u[2] > 0.125 and wp.length(wp.vec3(u[0], u[1], 0.0)) > 0.048:
            inside[i] = -1
        elif u[2] <= 0.125:
            old = dv
            up = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
            if u[2] < 0.082:
                p += up * (0.082 - u[2])
                dv -= up * wp.min(wp.dot(dv - wall, up), 0.0)
            radial = wp.vec3(u[0], u[1], 0.0)
            depth = wp.length(radial) - 0.015 - 0.65 * (u[2] - 0.079)
            if depth > 0.0:
                normal = wp.quat_rotate(q, wp.normalize(wp.normalize(radial) - wp.vec3(0.0, 0.0, 0.65)))
                p -= normal * (depth * 0.8384)
                dv -= normal * wp.max(wp.dot(dv - wall, normal), 0.0)
            impulse = (old - dv) * (MASS / (dt * float(SUB)))
            wp.atomic_add(force, b, wp.spatial_vector(impulse, wp.cross(p - com, impulse)))
    else:
        floor = float(-0.837)
        if p[0] > 0.67 and p[0] < 1.59 and wp.abs(p[1]) < 0.48 and x[i][2] >= 0.0:
            floor = 0.003
        if p[2] < floor:
            p[2] = floor
            dv = wp.vec3(0.975 * dv[0], 0.975 * dv[1], -0.08 * dv[2])
    x[i] = p
    v[i] = dv


class Champagne:
    def __init__(self, cups, dt):
        sample = []
        for k in range(5):
            z = 0.083 + k * SPACING
            for i in range(-6, 7):
                for j in range(-6, 7):
                    if SPACING * np.hypot(i, j) < 0.015 + 0.65 * (z - 0.079):
                        sample.append([i * SPACING, j * SPACING, z])
        points = (cups[:, None, :3] + np.array(sample)).reshape(-1, 3)
        self.dt = dt / SUB
        self.n = len(points)
        print(f"SPH {len(sample)} samples per glass, {self.n} total")
        self.grid = wp.HashGrid(64, 64, 64)
        self.grid.reserve(self.n)
        self.x = wp.array(points, dtype=wp.vec3)
        self.v = wp.zeros_like(self.x)
        self.a = wp.zeros_like(self.x)
        self.rho = wp.zeros(self.n, dtype=float)
        self.inside = wp.array(np.repeat(np.arange(len(cups)), len(sample)), dtype=int)

    def step(self, state):
        for sub in range(SUB):
            self.grid.build(self.x, H)
            wp.launch(compute_density, self.n, [self.grid.id, self.x, self.rho, NORM, H])
            wp.launch(acceleration, self.n, [self.grid.id, self.x, self.v, self.rho, self.a])
            wp.launch(
                move,
                self.n,
                [self.x, self.v, self.a, state.body_q, state.body_qd, state.body_f, self.inside, self.dt, float(sub)],
            )
