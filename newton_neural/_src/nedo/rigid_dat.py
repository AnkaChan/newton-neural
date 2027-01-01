# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Rigid pair DAT for Newton releases that only implement the rigid-soft pass.

Use VBD's division planes, rotation sweeps and body motion limits. Each contact contributes two
bounds on the motion since detection. Reduce those bounds into VBD's per-body truncation factors.
"""

from __future__ import annotations

import newton
import numpy as np
import warp as wp

from .vbd_access import contact_surface_separation, rigid


def motion_budget(model: newton.Model, relaxation: float) -> float:
    """Bound the combined motion of two shapes that were outside detection range."""
    if model.shape_count < 2:
        return np.inf
    reach = model.shape_gap.numpy() + model.shape_margin.numpy()
    if model._has_body_variants:
        geometry = model._variant_shape_geometry
        variants = geometry["shape_gap"].numpy() + geometry["shape_margin"].numpy()
        if variants.size:
            # Two replicas may select the same variant.
            reach = np.append(reach, [variants.min()] * 2)
    distance = float(np.partition(reach, 1)[:2].sum())
    if not np.isfinite(distance) or distance <= 0.0:
        raise ValueError("rigid_rigid_enable_dat requires a positive minimum pair gap plus margin")
    return 0.5 * relaxation * distance


@wp.func
def _limit_anchor(
    body: int,
    reference: wp.array[wp.transform],
    pose: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    anchor: wp.vec3,
    normal: wp.vec3,
    plane: wp.vec3,
    clearance: float,
    relaxation: float,
    factors: wp.array[float],
):
    if body >= 0:
        center, shift, axis, angle = rigid.rigid_pose_delta(reference[body], pose[body], com[body])
        if wp.length_sq(shift) > 0.0 or angle != 0.0:
            t = rigid.rigid_trajectory_truncation_t(
                normal,
                plane,
                center,
                shift,
                axis,
                angle,
                anchor - center,
                relaxation,
                maximum_signed_distance=-clearance,
            )
            if t < 1.0:
                wp.atomic_min(factors, body, t)


@wp.kernel(enable_backward=False)
def limit_rigid_pairs(
    count: wp.array[wp.int32],
    shape0: wp.array[wp.int32],
    shape1: wp.array[wp.int32],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    margin0: wp.array[float],
    margin1: wp.array[float],
    shape_body: wp.array[wp.int32],
    shape_margin: wp.array[float],
    reference: wp.array[wp.transform],
    pose: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    relaxation: float,
    factors: wp.array[float],
):
    i = wp.tid()
    if i >= count[0] or shape0[i] < 0 or shape1[i] < 0:
        return
    a, b = shape_body[shape0[i]], shape_body[shape1[i]]
    if a == b:
        return

    n = normal[i]
    p = wp.transform_point(reference[a], point0[i]) if a >= 0 else point0[i]
    q = wp.transform_point(reference[b], point1[i]) if b >= 0 else point1[i]
    # The skeleton anchors can carry a sphere or capsule radius. Allow the force margins to compress.
    r = wp.max(0.0, margin0[i] - shape_margin[shape0[i]])
    s = wp.max(0.0, margin1[i] - shape_margin[shape1[i]])
    gap = wp.max(0.0, contact_surface_separation(p, q, n, r, s))
    eps = rigid.dat_separation_epsilon(wp.max(1.0, wp.max(wp.max(wp.abs(p)) + r, wp.max(wp.abs(q)) + s)))
    approach_a = float(0.0)
    approach_b = float(0.0)
    if a >= 0:
        approach_a = wp.max(0.0, wp.dot(n, wp.transform_point(pose[a], point0[i]) - p))
    if b >= 0:
        approach_b = wp.max(0.0, wp.dot(-n, wp.transform_point(pose[b], point1[i]) - q))
    plane, _ = rigid.place_dat_division_plane(n, p + r * n, gap, approach_b, approach_a, eps)
    _limit_anchor(a, reference, pose, com, p, n, plane, r + eps, relaxation, factors)
    _limit_anchor(b, reference, pose, com, q, -n, plane, s + eps, relaxation, factors)
