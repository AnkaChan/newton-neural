# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Complete-primitive DAT separation and truncation functions.

See third_party/NOTICE.newton-dat.md for source attribution.
"""
import warp as wp

from ..geometry.warp_distance import triangle_closest_point

wp.set_module_options({"enable_backward": False})

_SMALL_LENGTH_EPS = wp.constant(1.0e-9)
DAT_SEPARATION_EPS = wp.constant(1.0e-6)
_FLOAT32_EPS = wp.constant(1.1920929e-7)
DAT_ULP_FACTOR = wp.constant(4.0)


@wp.func
def dat_separation_epsilon(coordinate_scale: float):
    """Return a representable DAT half-band at the given coordinate scale."""
    return wp.max(DAT_SEPARATION_EPS, DAT_ULP_FACTOR * _FLOAT32_EPS * coordinate_scale)

@wp.func
def _certify_primitive_pair_separator(
    raw_n: wp.vec3,
    soft_vertices: wp.mat33,
    soft_count: int,
    rigid_vertices: wp.mat33,
    rigid_count: int,
):
    """Accept an axis only if it separates every vertex of the two primitives."""
    length = wp.length(raw_n)
    if length <= _SMALL_LENGTH_EPS:
        return False, wp.vec3(0.0), soft_vertices[0], rigid_vertices[0], float(0.0)
    n = raw_n / length

    # A local origin preserves small gaps lost when subtracting world projections.
    origin = rigid_vertices[0]
    soft_support = soft_vertices[0]
    soft_projection = wp.dot(n, soft_vertices[0] - origin)
    for i in range(1, soft_count):
        vertex = soft_vertices[i]
        projection = wp.dot(n, vertex - origin)
        if projection < soft_projection:
            soft_projection = projection
            soft_support = vertex

    rigid_support = rigid_vertices[0]
    rigid_projection = float(0.0)
    for i in range(1, rigid_count):
        vertex = rigid_vertices[i]
        projection = wp.dot(n, vertex - origin)
        if projection > rigid_projection:
            rigid_projection = projection
            rigid_support = vertex

    gap = soft_projection - rigid_projection
    # Zero-gap half-spaces allow tangential intersections, so reject this axis.
    valid = gap > 0.0
    return valid, n, soft_support, rigid_support, gap

@wp.func
def _certify_unoriented_primitive_pair_separator(
    axis: wp.vec3,
    positive_vertices: wp.mat33,
    positive_count: int,
    negative_vertices: wp.mat33,
    negative_count: int,
):
    valid, n, positive_support, negative_support, gap = _certify_primitive_pair_separator(
        axis,
        positive_vertices,
        positive_count,
        negative_vertices,
        negative_count,
    )
    if valid:
        return valid, n, positive_support, negative_support, gap
    return _certify_primitive_pair_separator(
        -axis,
        positive_vertices,
        positive_count,
        negative_vertices,
        negative_count,
    )

@wp.func
def _normalized_feature_cross(first: wp.vec3, second: wp.vec3):
    first_length_sq = wp.length_sq(first)
    second_length_sq = wp.length_sq(second)
    if (
        first_length_sq <= _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS
        or second_length_sq <= _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS
    ):
        return wp.vec3(0.0)
    feature_cross = wp.cross(first, second)
    cross_length_sq = wp.length_sq(feature_cross)
    # Near-parallel features give an unstable float32 normal; try other axes.
    threshold_sq = 1.0e-8 * first_length_sq * second_length_sq
    if cross_length_sq <= threshold_sq:
        return wp.vec3(0.0)
    # Normalize here so the axis-length check is independent of feature size.
    return feature_cross / wp.sqrt(cross_length_sq)

@wp.func
def _closest_point_on_segment_stable(point: wp.vec3, segment_a: wp.vec3, segment_b: wp.vec3):
    """Project a point onto a segment from the numerically nearer endpoint."""
    direction = segment_b - segment_a
    length_sq = wp.length_sq(direction)
    if length_sq <= _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS:
        return segment_a

    if wp.length_sq(point - segment_a) <= wp.length_sq(point - segment_b):
        t = wp.clamp(wp.dot(point - segment_a, direction) / length_sq, 0.0, 1.0)
        return segment_a + t * direction

    reverse_direction = -direction
    t = wp.clamp(wp.dot(point - segment_b, reverse_direction) / length_sq, 0.0, 1.0)
    return segment_b + t * reverse_direction

@wp.func
def find_vertex_triangle_separator(
    vertex: wp.vec3,
    triangle_a: wp.vec3,
    triangle_b: wp.vec3,
    triangle_c: wp.vec3,
    normal_hint: wp.vec3,
    separation_eps: float = DAT_SEPARATION_EPS,
):
    """Find a plane separating the whole triangle from the vertex.

    The normal points toward the vertex. If the closest-point axis cannot fit
    the separation band, choose the fallback axis with the largest support gap.
    """
    vertex_primitive = wp.mat33(0.0)
    vertex_primitive[0] = vertex
    triangle = wp.mat33(0.0)
    triangle[0] = triangle_a
    triangle[1] = triangle_b
    triangle[2] = triangle_c

    closest, _bary = triangle_closest_point(triangle_a, triangle_b, triangle_c, vertex)
    closest_axis = vertex - closest
    closest_axis_length = wp.length(closest_axis)

    # A closest-point gap alone does not certify separation of the whole triangle.
    if closest_axis_length >= 2.0 * separation_eps:
        valid, n, vertex_support, triangle_support, gap = _certify_primitive_pair_separator(
            closest_axis,
            vertex_primitive,
            1,
            triangle,
            3,
        )
        if valid and gap >= 2.0 * separation_eps:
            return valid, n, vertex_support, triangle_support, gap, 0

    face_axis = _normalized_feature_cross(triangle_b - triangle_a, triangle_c - triangle_a)
    best_valid = False
    best_n = wp.vec3(0.0)
    best_vertex_support = vertex
    best_triangle_support = triangle_a
    best_gap = float(0.0)
    best_candidate_index = int(-1)

    for candidate_index in range(6):
        candidate_axis = closest_axis
        if candidate_index == 1:
            candidate_axis = face_axis
        elif candidate_index >= 2 and candidate_index <= 4:
            edge_start = int(0)
            edge_end = candidate_index - 1
            if candidate_index == 4:
                edge_start = int(1)
                edge_end = int(2)
            candidate_axis = wp.cross(face_axis, triangle[edge_end] - triangle[edge_start])
        elif candidate_index == 5:
            candidate_axis = normal_hint

        valid, n, vertex_support, triangle_support, gap = _certify_unoriented_primitive_pair_separator(
            candidate_axis,
            vertex_primitive,
            1,
            triangle,
            3,
        )
        if valid and (not best_valid or gap > best_gap):
            best_valid = True
            best_n = n
            best_vertex_support = vertex_support
            best_triangle_support = triangle_support
            best_gap = gap
            best_candidate_index = candidate_index

    return best_valid, best_n, best_vertex_support, best_triangle_support, best_gap, best_candidate_index

@wp.func
def find_edge_edge_separator(
    edge0_a: wp.vec3,
    edge0_b: wp.vec3,
    edge1_a: wp.vec3,
    edge1_b: wp.vec3,
    normal_hint: wp.vec3,
    separation_eps: float = DAT_SEPARATION_EPS,
):
    """Find a plane separating both complete edges, with its normal toward edge 0.

    If the closest-point axis cannot fit the separation band, choose the
    fallback axis with the largest support gap.
    """
    edge0_vertices = wp.mat33(0.0)
    edge0_vertices[0] = edge0_a
    edge0_vertices[1] = edge0_b
    edge1_vertices = wp.mat33(0.0)
    edge1_vertices[0] = edge1_a
    edge1_vertices[1] = edge1_b

    edge0 = edge0_b - edge0_a
    edge1 = edge1_b - edge1_a
    # Warp compares its final argument against squared edge lengths.
    closest_parameters = wp.closest_point_edge_edge(
        edge0_a,
        edge0_b,
        edge1_a,
        edge1_b,
        _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS,
    )
    general_closest_axis = edge0_a + closest_parameters[0] * edge0 - edge1_a - closest_parameters[1] * edge1

    best_valid, best_n, best_edge0_support, best_edge1_support, best_gap = _certify_unoriented_primitive_pair_separator(
        general_closest_axis,
        edge0_vertices,
        2,
        edge1_vertices,
        2,
    )
    best_candidate_index = int(0)
    if not best_valid:
        best_candidate_index = int(-1)
    elif best_gap >= 2.0 * separation_eps:
        return best_valid, best_n, best_edge0_support, best_edge1_support, best_gap, best_candidate_index

    edge0_length_sq = wp.length_sq(edge0)
    edge1_length_sq = wp.length_sq(edge1)
    edge_cross_axis = _normalized_feature_cross(edge1, edge0)

    for candidate_index in range(1, 9):
        candidate_axis = edge_cross_axis
        if candidate_index == 2:
            candidate_axis = edge0_a - _closest_point_on_segment_stable(edge0_a, edge1_a, edge1_b)
        elif candidate_index == 3:
            candidate_axis = edge0_b - _closest_point_on_segment_stable(edge0_b, edge1_a, edge1_b)
        elif candidate_index == 4:
            candidate_axis = _closest_point_on_segment_stable(edge1_a, edge0_a, edge0_b) - edge1_a
        elif candidate_index == 5:
            candidate_axis = _closest_point_on_segment_stable(edge1_b, edge0_a, edge0_b) - edge1_b
        elif candidate_index == 6:
            candidate_axis = wp.vec3(0.0)
            if edge0_length_sq > _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS:
                candidate_axis = general_closest_axis - wp.dot(general_closest_axis, edge0) / edge0_length_sq * edge0
        elif candidate_index == 7:
            candidate_axis = wp.vec3(0.0)
            if edge1_length_sq > _SMALL_LENGTH_EPS * _SMALL_LENGTH_EPS:
                candidate_axis = general_closest_axis - wp.dot(general_closest_axis, edge1) / edge1_length_sq * edge1
        elif candidate_index == 8:
            candidate_axis = normal_hint

        valid, n, edge0_support, edge1_support, gap = _certify_unoriented_primitive_pair_separator(
            candidate_axis,
            edge0_vertices,
            2,
            edge1_vertices,
            2,
        )
        if valid and (not best_valid or gap > best_gap):
            best_valid = True
            best_n = n
            best_edge0_support = edge0_support
            best_edge1_support = edge1_support
            best_gap = gap
            best_candidate_index = candidate_index

    return best_valid, best_n, best_edge0_support, best_edge1_support, best_gap, best_candidate_index

@wp.func
def place_dat_division_plane(
    n: wp.vec3,
    negative_support: wp.vec3,
    gap: float,
    positive_approach: float,
    negative_approach: float,
    separation_eps: float = DAT_SEPARATION_EPS,
):
    """Allocate clearance in proportion to each primitive's approaching motion.

    ``n`` points from the negative support toward the positive primitive.
    Reserve at least 5% of the gap and ``separation_eps`` on each side when
    the gap permits; otherwise use its midpoint.
    """
    lmbd = float(0.5)
    if gap >= 2.0 * separation_eps:
        total_approach = positive_approach + negative_approach
        if total_approach > 0.0:
            lmbd = negative_approach / total_approach

        minimum_fraction = wp.max(0.05, separation_eps / gap)
        lmbd = wp.clamp(lmbd, minimum_fraction, 1.0 - minimum_fraction)

    plane_distance = lmbd * gap
    plane_point = negative_support + plane_distance * n
    return plane_point, lmbd

@wp.func
def planar_truncation_t(
    v: wp.vec3,
    delta_v: wp.vec3,
    n: wp.vec3,
    d: wp.vec3,
    gamma_r: float,
    minimum_signed_distance: float = 0.0,
):
    """Limit motion across ``dot(n, x - d) >= minimum_signed_distance``.

    A start outside the allowed side may move closer but not farther away.
    A start inside backs off from the crossing by ``gamma_r``.
    """
    s0 = wp.dot(n, v - d) - minimum_signed_distance
    normal_displacement = wp.dot(n, delta_v)
    s1 = s0 + normal_displacement

    if s0 < 0.0:
        if s1 >= s0:
            return 1.0
        return 0.0

    if s1 >= 0.0:
        return 1.0

    t = s0 / (s0 - s1)
    t = wp.clamp(t * gamma_r, 0.0, 1.0)
    return t


@wp.func
def create_vertex_triangle_division_plane_closest_pt(
    v: wp.vec3,
    delta_v: wp.vec3,
    t1: wp.vec3,
    delta_t1: wp.vec3,
    t2: wp.vec3,
    delta_t2: wp.vec3,
    t3: wp.vec3,
    delta_t3: wp.vec3,
):
    """Return validity, a normal toward the vertex, a plane point, and clearance."""
    coordinate_scale = float(1.0)
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(v)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(t1)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(t2)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(t3)))
    separation_eps = dat_separation_epsilon(coordinate_scale)

    valid, n, _vertex_support, triangle_support, gap, _candidate_index = find_vertex_triangle_separator(
        v, t1, t2, t3, wp.vec3(0.0), separation_eps
    )
    if not valid:
        return False, wp.vec3(0.0), v, separation_eps

    delta_v_n = wp.max(-wp.dot(n, delta_v), 0.0)
    delta_t_n = wp.max(
        wp.vec4(
            wp.dot(n, delta_t1),
            wp.dot(n, delta_t2),
            wp.dot(n, delta_t3),
            0.0,
        )
    )

    d, _lmbd = place_dat_division_plane(n, triangle_support, gap, delta_v_n, delta_t_n, separation_eps)
    return True, n, d, separation_eps

@wp.func
def create_edge_edge_division_plane_closest_pt(
    e0_v0_pos: wp.vec3,
    delta_e0_v0: wp.vec3,
    e0_v1_pos: wp.vec3,
    delta_e0_v1: wp.vec3,
    e1_v0_pos: wp.vec3,
    delta_e1_v0: wp.vec3,
    e1_v1_pos: wp.vec3,
    delta_e1_v1: wp.vec3,
):
    """Return validity, a normal toward edge 0, a plane point, and clearance."""
    coordinate_scale = float(1.0)
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(e0_v0_pos)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(e0_v1_pos)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(e1_v0_pos)))
    coordinate_scale = wp.max(coordinate_scale, wp.max(wp.abs(e1_v1_pos)))
    separation_eps = dat_separation_epsilon(coordinate_scale)

    valid, n, _edge0_support, edge1_support, gap, _candidate_index = find_edge_edge_separator(
        e0_v0_pos, e0_v1_pos, e1_v0_pos, e1_v1_pos, wp.vec3(0.0), separation_eps
    )
    if not valid:
        return False, wp.vec3(0.0), e0_v0_pos, separation_eps

    delta_e0 = wp.max(
        wp.vec3(
            -wp.dot(n, delta_e0_v0),
            -wp.dot(n, delta_e0_v1),
            0.0,
        )
    )
    delta_e1 = wp.max(
        wp.vec3(
            wp.dot(n, delta_e1_v0),
            wp.dot(n, delta_e1_v1),
            0.0,
        )
    )

    d, _lmbd = place_dat_division_plane(n, edge1_support, gap, delta_e0, delta_e1, separation_eps)
    return True, n, d, separation_eps
