import warp as wp


# Copyright (c) 2025-2026 The Newton Developers; Apache-2.0.
# See third_party/NOTICE.newton-dat.md.


@wp.func
def thin_triangle_closest_point(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    closest, bary = a, wp.vec3(1.0, 0.0, 0.0)
    best = wp.length_sq(p - a)
    ab, ac = b - a, c - a
    normal = wp.cross(ab, ac)
    area_squared = wp.length_sq(normal)
    if area_squared > 0.0:
        v = wp.dot(wp.cross(p - a, ac), normal) / area_squared
        w = wp.dot(wp.cross(ab, p - a), normal) / area_squared
        u = 1.0 - v - w
        if u >= 0.0 and v >= 0.0 and w >= 0.0:
            closest = a + v * ab + w * ac
            bary = wp.vec3(u, v, w)
            best = wp.length_sq(p - closest)
    for edge in range(3):
        start, end = a, b
        start_id, end_id = int(0), int(1)
        if edge == 1:
            start, end = a, c
            start_id, end_id = 0, 2
        elif edge == 2:
            start, end = b, c
            start_id, end_id = 1, 2
        direction = end - start
        squared = wp.length_sq(direction)
        t = float(0.0)
        if squared > 0.0:
            t = wp.clamp(wp.dot(p - start, direction) / squared, 0.0, 1.0)
        point = start + t * direction
        distance = wp.length_sq(p - point)
        if distance < best:
            best, closest = distance, point
            bary = wp.vec3(0.0)
            bary[start_id] = 1.0 - t
            bary[end_id] = t
    return closest, bary


@wp.func
def triangle_closest_point(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    """Return the closest point and barycentric coordinates."""
    ab = b - a
    ac = c - a
    ap = p - a
    edge_squared = wp.max(wp.length_sq(ab), wp.max(wp.length_sq(ac), wp.length_sq(c - b)))
    # Dot-product region tests lose precision when squared area approaches
    # float32 roundoff relative to the fourth power of the edge length.
    if wp.length_sq(wp.cross(ab, ac)) <= 1.0e-6 * edge_squared * edge_squared:
        return thin_triangle_closest_point(a, b, c, p)

    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        bary = wp.vec3(1.0, 0.0, 0.0)
        return a, bary

    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        bary = wp.vec3(0.0, 1.0, 0.0)
        return b, bary

    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        bary = wp.vec3(0.0, 0.0, 1.0)
        return c, bary

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        bary = wp.vec3(1.0 - v, v, 0.0)
        return a + v * ab, bary

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        v = d2 / (d2 - d6)
        bary = wp.vec3(1.0 - v, 0.0, v)
        return a + v * ac, bary

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        v = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        bary = wp.vec3(0.0, 1.0 - v, v)
        return b + v * (c - b), bary

    # Cancellation on nearly collinear faces can invalidate the interior region.
    # Compare the projection and boundary when region arithmetic is inconsistent.
    if va < 0.0 or vb < 0.0 or vc < 0.0 or va + vb + vc <= 0.0:
        return thin_triangle_closest_point(a, b, c, p)
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    bary = wp.vec3(1.0 - v - w, v, w)
    return a + v * ab + w * ac, bary
