"""Block-parallel contact queries on a periodic uniform grid."""
import triton
import triton.language as tl


@triton.jit
def histogram(KEYS, COUNTS, N: tl.constexpr, B: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    keys = tl.load(KEYS + rows, rows < N, 0)
    tl.atomic_add(COUNTS + keys, 1, rows < N, sem='relaxed')


@triton.jit
def pack(COUNTS, CACHED, OFFSETS, SOURCES, TARGETS, N: tl.constexpr, CAP: tl.constexpr,
         R: tl.constexpr, B: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    lane = tl.arange(0, B)
    count = tl.load(COUNTS + rows, rows < N, 0).to(tl.int32)
    offset = tl.load(OFFSETS + rows, rows < N, 0)
    maximum = tl.max(count, 0)
    for start in range(0, maximum, B):
        slots = start + lane
        valid = (rows[:, None] < N) & (slots[None, :] < count[:, None])
        target = tl.load(CACHED + rows[:, None] * CAP + slots[None, :], valid, 0)
        output = offset[:, None] + slots[None, :]
        tl.store(SOURCES + output, rows[:, None].to(tl.int64), valid)
        tl.store(TARGETS + output, target, valid)


@triton.jit
def dot(ax, ay, az, bx, by, bz):
    return tl.fma(ax, bx, tl.fma(ay, by, az * bz))


@triton.jit
def diff_product(a, b, c, d):
    cd = c * d
    return tl.fma(a, b, -cd) + tl.fma(-c, d, cd)


@triton.jit
def segment_distance(px, py, pz, qx, qy, qz, cx, cy, cz, dx, dy, dz, eps):
    ux = qx - px
    uy = qy - py
    uz = qz - pz
    vx = dx - cx
    vy = dy - cy
    vz = dz - cz
    rx = px - cx
    ry = py - cy
    rz = pz - cz
    a = dot(ux, uy, uz, ux, uy, uz)
    e = dot(vx, vy, vz, vx, vy, vz)
    f = dot(vx, vy, vz, rx, ry, rz)
    c = dot(ux, uy, uz, rx, ry, rz)
    b = dot(ux, uy, uz, vx, vy, vz)
    denom = diff_product(a, e, b, b)
    s = tl.where(denom > 0, tl.minimum(1.0, tl.maximum(0.0, diff_product(b, f, c, e) / denom)), 0.0)
    t = (b * s + f) / e
    s = tl.where(t < 0, tl.minimum(1.0, tl.maximum(0.0, -c / a)), tl.where(t > 1, tl.minimum(1.0, tl.maximum(0.0, (b - c) / a)), s))
    t = tl.minimum(1.0, tl.maximum(0.0, t))
    s = tl.where(e <= eps, tl.minimum(1.0, tl.maximum(0.0, -c / a)), s)
    s = tl.where(a <= eps, 0.0, s)
    t = tl.where(a <= eps, tl.minimum(1.0, tl.maximum(0.0, f / e)), t)
    t = tl.where(e <= eps, 0.0, t)
    x = tl.fma(t, vx, cx) - tl.fma(s, ux, px)
    y = tl.fma(t, vy, cy) - tl.fma(s, uy, py)
    z = tl.fma(t, vz, cz) - tl.fma(s, uz, pz)
    return tl.sqrt(dot(x, y, z, x, y, z))


@triton.jit
def point_segment_sq(px, py, pz, ax, ay, az, bx, by, bz):
    dx = bx - ax
    dy = by - ay
    dz = bz - az
    denom = dot(dx, dy, dz, dx, dy, dz)
    t = tl.where(denom > 0, tl.minimum(1.0, tl.maximum(0.0, dot(px - ax, py - ay, pz - az, dx, dy, dz) / denom)), 0.0)
    x = px - tl.fma(t, dx, ax)
    y = py - tl.fma(t, dy, ay)
    z = pz - tl.fma(t, dz, az)
    return dot(x, y, z, x, y, z)


@triton.jit
def triangle_distance(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz):
    ux = bx - ax
    uy = by - ay
    uz = bz - az
    vx = cx - ax
    vy = cy - ay
    vz = cz - az
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    area = dot(nx, ny, nz, nx, ny, nz)
    rx = px - ax
    ry = py - ay
    rz = pz - az
    v = dot(ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx, nx, ny, nz) / area
    w = dot(uy * rz - uz * ry, uz * rx - ux * rz, ux * ry - uy * rx, nx, ny, nz) / area
    inside = (area > 0) & (v >= 0) & (w >= 0) & (1.0 - v - w >= 0)
    x = px - (ax + v * ux + w * vx)
    y = py - (ay + v * uy + w * vy)
    z = pz - (az + v * uz + w * vz)
    best = tl.where(inside, dot(x, y, z, x, y, z), float('inf'))
    best = tl.minimum(best, point_segment_sq(px, py, pz, ax, ay, az, bx, by, bz))
    best = tl.minimum(best, point_segment_sq(px, py, pz, ax, ay, az, cx, cy, cz))
    best = tl.minimum(best, point_segment_sq(px, py, pz, bx, by, bz, cx, cy, cz))
    return tl.sqrt(best)


@triton.jit
def query(X, PRIMITIVES, ORDER, OFFSETS, FILTERS, TARGETS, COUNTS, CELL, radius, epsilon, E: tl.constexpr, CAP: tl.constexpr, B: tl.constexpr, VT: tl.constexpr, HALF: tl.constexpr = False):
    source = tl.program_id(0)
    lane = tl.arange(0, B)
    cell = tl.load(CELL)
    if VT:
        px = tl.load(X + source * 3)
        py = tl.load(X + source * 3 + 1)
        pz = tl.load(X + source * 3 + 2)
        qx = px
        qy = py
        qz = pz
    else:
        a = tl.load(PRIMITIVES + source * 2)
        b = tl.load(PRIMITIVES + source * 2 + 1)
        px = tl.load(X + a * 3)
        py = tl.load(X + a * 3 + 1)
        pz = tl.load(X + a * 3 + 2)
        qx = tl.load(X + b * 3)
        qy = tl.load(X + b * 3 + 1)
        qz = tl.load(X + b * 3 + 2)
    margin = cell + 1e-06
    lx = tl.floor((tl.minimum(px, qx) - margin) / cell).to(tl.int32)
    hx = tl.floor((tl.maximum(px, qx) + margin) / cell).to(tl.int32)
    ly = tl.floor((tl.minimum(py, qy) - margin) / cell).to(tl.int32)
    hy = tl.floor((tl.maximum(py, qy) + margin) / cell).to(tl.int32)
    lz = tl.floor((tl.minimum(pz, qz) - margin) / cell).to(tl.int32)
    hz = tl.floor((tl.maximum(pz, qz) + margin) / cell).to(tl.int32)
    begin_x = lx & 63
    width = hx - lx + 1
    end_x = tl.minimum(64, begin_x + width)
    # A query spans at most five cells per axis: 25 yz rows and two x wraps.
    # Pack these ranges together before the narrow phase, retaining traversal order.
    segment = tl.arange(0, 64)
    ny = hy - ly + 1
    y = ly + (segment // 2) % ny
    z = lz + (segment // 2) // ny
    start = tl.where((segment & 1) == 0, begin_x, 0)
    end = tl.where((segment & 1) == 0, end_x, tl.maximum(0, begin_x + width - 64))
    base = (z & 63) * 4096 + (y & 63) * 64
    first = tl.load(OFFSETS + base + start, z <= hz, 0)
    last = tl.load(OFFSETS + base + end, z <= hz, 0)
    sizes = (last - first).to(tl.int32)
    cumulative = tl.cumsum(sizes, 0)
    total = tl.sum(sizes, 0)
    count = tl.full((), 0, tl.int32)
    for chunk in range(0, total, B):
        index = chunk + lane
        group = tl.full((B,), 0, tl.int32)
        for shift in tl.static_range(5, -1, -1):
            probe = group + (1 << shift)
            boundary = tl.gather(cumulative, tl.minimum(probe - 1, 63), 0)
            group = tl.where((probe < 64) & (boundary <= index), probe, group)
        previous = tl.gather(cumulative, tl.maximum(group - 1, 0), 0)
        row = tl.gather(first, group, 0) + index - tl.where(group > 0, previous, 0)
        valid = index < total
        other = tl.load(ORDER + row, valid, 0)
        distance = tl.full((B,), float('inf'), tl.float32)
        if VT:
            c = tl.load(PRIMITIVES + other * 3, valid, 0)
            d = tl.load(PRIMITIVES + other * 3 + 1, valid, 0)
            e = tl.load(PRIMITIVES + other * 3 + 2, valid, 0)
            valid = valid & (source != c) & (source != d) & (source != e)
            cx = tl.load(X + c * 3, valid, 0)
            cy = tl.load(X + c * 3 + 1, valid, 0)
            cz = tl.load(X + c * 3 + 2, valid, 0)
            dx = tl.load(X + d * 3, valid, 0)
            dy = tl.load(X + d * 3 + 1, valid, 0)
            dz = tl.load(X + d * 3 + 2, valid, 0)
            ex = tl.load(X + e * 3, valid, 0)
            ey = tl.load(X + e * 3 + 1, valid, 0)
            ez = tl.load(X + e * 3 + 2, valid, 0)
            ax = tl.maximum(tl.maximum(tl.minimum(cx, tl.minimum(dx, ex)) - px, px - tl.maximum(cx, tl.maximum(dx, ex))), 0.0)
            ay = tl.maximum(tl.maximum(tl.minimum(cy, tl.minimum(dy, ey)) - py, py - tl.maximum(cy, tl.maximum(dy, ey))), 0.0)
            az = tl.maximum(tl.maximum(tl.minimum(cz, tl.minimum(dz, ez)) - pz, pz - tl.maximum(cz, tl.maximum(dz, ez))), 0.0)
            valid = valid & (dot(ax, ay, az, ax, ay, az) < (radius + 1e-06) * (radius + 1e-06))
            if tl.sum(valid.to(tl.int32), 0) > 0:
                distance = triangle_distance(px, py, pz, cx, cy, cz, dx, dy, dz, ex, ey, ez)
        else:
            c = tl.load(PRIMITIVES + other * 2, valid, 0)
            d = tl.load(PRIMITIVES + other * 2 + 1, valid, 0)
            valid = valid & (a != c) & (a != d) & (b != c) & (b != d)
            if HALF:
                # One record per unordered edge pair: the other direction repeats the same geometry.
                valid = valid & (other > source)
            cx = tl.load(X + c * 3, valid, 0)
            cy = tl.load(X + c * 3 + 1, valid, 0)
            cz = tl.load(X + c * 3 + 2, valid, 0)
            dx = tl.load(X + d * 3, valid, 0)
            dy = tl.load(X + d * 3 + 1, valid, 0)
            dz = tl.load(X + d * 3 + 2, valid, 0)
            ax = tl.maximum(tl.maximum(tl.minimum(px, qx) - tl.maximum(cx, dx), tl.minimum(cx, dx) - tl.maximum(px, qx)), 0.0)
            ay = tl.maximum(tl.maximum(tl.minimum(py, qy) - tl.maximum(cy, dy), tl.minimum(cy, dy) - tl.maximum(py, qy)), 0.0)
            az = tl.maximum(tl.maximum(tl.minimum(pz, qz) - tl.maximum(cz, dz), tl.minimum(cz, dz) - tl.maximum(pz, qz)), 0.0)
            valid = valid & (dot(ax, ay, az, ax, ay, az) < (radius + 1e-06) * (radius + 1e-06))
            if tl.sum(valid.to(tl.int32), 0) > 0:
                distance = segment_distance(px, py, pz, qx, qy, qz, cx, cy, cz, dx, dy, dz, epsilon)
        valid = valid & (distance < radius)
        key = source.to(tl.int64) * E + other
        bits = tl.load(FILTERS + (key >> 6), valid, 0)
        valid = valid & ((bits & (tl.full((), 1, tl.int64) << (key & 63))) == 0)
        rank = tl.cumsum(valid.to(tl.int32), 0) - 1
        tl.store(TARGETS + source * CAP + count + rank, other, valid & (count + rank < CAP))
        count += tl.sum(valid.to(tl.int32), 0)
    tl.store(COUNTS + source, count)
