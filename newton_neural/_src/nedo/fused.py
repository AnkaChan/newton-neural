# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright 2026 Jingyu Zhou, Chenyang Zhou, Anka He Chen
# SPDX-License-Identifier: Apache-2.0

"""Fuse the encoder, graph block and heads of the deployed deformable optimizer.

Adapted from zhojyu/nedo nn/fused.py at b857e45. Preserve Newton's FP32
residual stream, layer norms and neighbor reductions. Only linear layers
use the selected product precision. The direction head and group reduction run in the
graph kernel. A final kernel applies the global step controller to each
Newton normalization group. The regular Torch path remains the reference.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    import triton.language.extra.cuda.libdevice as libdevice
except ModuleNotFoundError as error:
    if error.name != "triton":
        raise
    triton = None


def _jit(function):
    """Allow package discovery on hosts without Triton."""
    return triton.jit(function) if triton is not None else None


@_jit
def _tile(W, k0, K: tl.constexpr, N: tl.constexpr):
    k = k0 + tl.arange(0, K)
    n = tl.arange(0, N)
    return tl.load(W + k[:, None] * N + n[None, :])


@_jit
def _dot(a, b, acc=None):
    # The encoder, neighbor projection and GELU inputs are sensitive to cancellation
    # in contact. Preserve IEEE inputs there. TF32 remains enabled for the
    # output projection of the MLP.
    if a.dtype == tl.float32:
        return tl.dot(a, b, acc, input_precision="ieee")
    else:
        return tl.dot(a, b, acc)


@_jit
def _linear_tile(xa, xb, W_TILE, B, n0, N: tl.constexpr):
    acc = _dot(xa, _tile(W_TILE, 0, 64, N))
    acc = _dot(xb, _tile(W_TILE, 64, 32, N), acc)
    return acc + tl.load(B + n0 + tl.arange(0, N))[None, :]


@_jit
def _normalize(a, b, EPS: tl.constexpr):
    mean = (tl.sum(a, 1) + tl.sum(b, 1)) * (1.0 / 96.0)
    a = a - mean[:, None]
    b = b - mean[:, None]
    variance = (tl.sum(a * a, 1) + tl.sum(b * b, 1)) * (1.0 / 96.0)
    scale = 1.0 / tl.sqrt(variance + EPS)
    return a * scale[:, None], b * scale[:, None]


@_jit
def _silu(x):
    return x * tl.sigmoid(x)


@_jit
def _gelu(x):
    return 0.5 * x * (1.0 + libdevice.erf(x * 0.7071067811865476))


@_jit
def _affine_norm(a, b, gamma, beta):
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    a, b = _normalize(a.to(tl.float32), b.to(tl.float32), 1.0e-5)
    a = a * tl.load(gamma + ca)[None, :] + tl.load(beta + ca)[None, :]
    b = b * tl.load(gamma + cb)[None, :] + tl.load(beta + cb)[None, :]
    return a, b


@_jit
def _linear(a, b, weights, bias):
    x = _linear_tile(a, b, weights, bias, 0, 64)
    y = _linear_tile(a, b, weights + 6144, bias, 64, 32)
    return x.to(weights.dtype.element_ty), y.to(weights.dtype.element_ty)


@_jit
def _activate(a, b):
    return _silu(a.to(tl.float32)).to(a.dtype), _silu(b.to(tl.float32)).to(b.dtype)


@_jit
def _encode(X, W1, B1, W2, B2, GAMMA, BETA, H, V, N, CHANNELS: tl.constexpr, BM: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    col = tl.arange(0, 32)
    keep = (rows < N)[:, None]
    x = tl.load(X + rows[:, None] * CHANNELS + col[None, :], keep & (col < CHANNELS)[None, :], 0).to(
        W1.dtype.element_ty
    )
    a = _dot(x, _tile(W1, 0, 32, 64)) + tl.load(B1 + ca)[None, :]
    b = _dot(x, _tile(W1 + 2048, 0, 32, 32)) + tl.load(B1 + cb)[None, :]
    a, b = _activate(a.to(W1.dtype.element_ty), b.to(W1.dtype.element_ty))
    a, b = _linear(a, b, W2, B2)
    tl.store(H + rows[:, None] * 96 + ca[None, :], a, keep)
    tl.store(H + rows[:, None] * 96 + cb[None, :], b, keep)
    a, b = _affine_norm(a, b, GAMMA, BETA)
    tl.store(V + rows[:, None] * 96 + ca[None, :], a, keep)
    tl.store(V + rows[:, None] * 96 + cb[None, :], b, keep)


@_jit
def _update(
    H,
    V,
    NEIGHBORS,
    DEGREE,
    INV,
    P,
    BP,
    G2,
    B2,
    W3,
    B3,
    W4,
    B4,
    GO,
    BO,
    DW,
    DB,
    DP,
    DBIAS,
    GROUP,
    POOL,
    OUT,
    N,
    SINGLE: tl.constexpr,
    PADDED: tl.constexpr,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    keep = (rows < N)[:, None]
    ma = tl.full((BM, 64), 0.0, tl.float32)
    mb = tl.full((BM, 32), 0.0, tl.float32)
    for slot in range(tl.load(DEGREE + pid)):
        source = tl.load(NEIGHBORS + slot * PADDED + rows)
        valid = (source < N)[:, None]
        ma += tl.load(V + source[:, None] * 96 + ca[None, :], valid, 0).to(tl.float32)
        mb += tl.load(V + source[:, None] * 96 + cb[None, :], valid, 0).to(tl.float32)

    inverse = tl.load(INV + rows, rows < N, 0)[:, None]
    ra, rb = _linear((ma * inverse).to(W3.dtype.element_ty), (mb * inverse).to(W3.dtype.element_ty), P, BP)
    ra = ra.to(tl.float32) + tl.load(H + rows[:, None] * 96 + ca[None, :], keep, 0)
    rb = rb.to(tl.float32) + tl.load(H + rows[:, None] * 96 + cb[None, :], keep, 0)
    xa, xb = _affine_norm(ra, rb, G2, B2)
    xa, xb = xa.to(W3.dtype.element_ty), xb.to(W3.dtype.element_ty)
    ha = tl.full((BM, 64), 0.0, tl.float32)
    hb = tl.full((BM, 32), 0.0, tl.float32)
    for chunk in range(6):
        t = _linear_tile(xa, xb, W3 + chunk * 6144, B3, chunk * 64, 64)
        t = _gelu(t.to(W3.dtype.element_ty).to(tl.float32)).to(W3.dtype.element_ty)
        ha = tl.dot(t, _tile(W4 + chunk * 4096, 0, 64, 64), ha)
        hb = tl.dot(t, _tile(W4 + 24576 + chunk * 2048, 0, 64, 32), hb)
    ra += (ha + tl.load(B4 + ca)[None, :]).to(W3.dtype.element_ty)
    rb += (hb + tl.load(B4 + cb)[None, :]).to(W3.dtype.element_ty)
    a, b = _affine_norm(ra, rb, GO, BO)
    # The global feature is the group mean of normalized nodes, including pins.
    # Reduce tiles first to avoid one atomic per channel per node on a large cloth.
    if SINGLE:
        tl.atomic_add(POOL + ca, tl.sum(tl.where(keep, a, 0.0), 0), sem="relaxed")
        tl.atomic_add(POOL + cb, tl.sum(tl.where(keep, b, 0.0), 0), sem="relaxed")
    else:
        groups = tl.load(GROUP + rows, rows < N, 0)
        first = tl.min(tl.where(rows < N, groups, 2147483647), 0)
        if first == tl.max(groups, 0):
            tl.atomic_add(POOL + first * 96 + ca, tl.sum(tl.where(keep, a, 0.0), 0), sem="relaxed")
            tl.atomic_add(POOL + first * 96 + cb, tl.sum(tl.where(keep, b, 0.0), 0), sem="relaxed")
        else:
            tl.atomic_add(POOL + groups[:, None] * 96 + ca[None, :], a, keep, sem="relaxed")
            tl.atomic_add(POOL + groups[:, None] * 96 + cb[None, :], b, keep, sem="relaxed")

    # G11's per-node head, without materializing another N x 96 activation.
    da, db = _linear(a.to(DW.dtype.element_ty), b.to(DW.dtype.element_ty), DW, DB)
    da, db = _activate(da, db)
    # Match the FP16 accumulation of the narrow three-output Torch projection.
    if da.dtype == tl.float16:
        direction = tl.dot(da, _tile(DP, 0, 64, 16), out_dtype=tl.float16)
        direction = tl.dot(db, _tile(DP, 64, 32, 16), direction, out_dtype=tl.float16)
        direction += tl.load(DBIAS + tl.arange(0, 16))[None, :].to(tl.float16)
    else:
        direction = _linear_tile(da, db, DP, DBIAS, 0, 16).to(DW.dtype.element_ty)
    cols = tl.arange(0, 16)
    tl.store(
        OUT + rows[:, None] * 3 + cols[None, :], libdevice.tanh(direction.to(tl.float32)), keep & (cols < 3)[None, :]
    )


@_jit
def _scale(POOL, INV_SIZE, W, B, PROJ, BIAS, LOG_SCALE, NEW_SCALE):
    # Deployed weights predict one log step per object/world. Unlike G11's
    # per-vertex scale, this head consumes the pooled signal, not a node row.
    group = tl.program_id(0)
    col = tl.arange(0, 128)
    mask = col < 96
    mean = tl.load(POOL + group * 96 + col, mask, 0.0) * tl.load(INV_SIZE + group)
    weights = tl.load(W + col[:, None] * 96 + col[None, :], mask[:, None] & mask[None, :], 0.0)
    x = mean.to(W.dtype.element_ty).to(tl.float32)
    y = tl.sum(x[None, :] * weights.to(tl.float32), 1) + tl.load(B + col, mask, 0.0)
    act = _silu(y.to(W.dtype.element_ty).to(tl.float32)).to(W.dtype.element_ty)
    out = tl.sum(act.to(tl.float32) * tl.load(PROJ + col, mask, 0.0).to(tl.float32), 0) + tl.load(BIAS)
    change = 2.0 * libdevice.tanh(out.to(W.dtype.element_ty).to(tl.float32) * 0.5) - 1.0
    tl.store(NEW_SCALE + group, tl.load(LOG_SCALE + group) + change)


@_jit
def _gradient_tiles(FORCE, FREE, GRAD, PARTS, N, BLOCK: tl.constexpr):
    # A single group would otherwise contend for one atomic sum per particle.
    tile = tl.program_id(0)
    idx = tile * BLOCK + tl.arange(0, BLOCK)
    free = tl.load(FREE + idx, idx < N, 0)
    x = -tl.load(FORCE + idx * 3, free, 0.0)
    y = -tl.load(FORCE + idx * 3 + 1, free, 0.0)
    z = -tl.load(FORCE + idx * 3 + 2, free, 0.0)
    tl.store(GRAD + idx * 3, x, idx < N)
    tl.store(GRAD + idx * 3 + 1, y, idx < N)
    tl.store(GRAD + idx * 3 + 2, z, idx < N)
    peak = tl.max(tl.maximum(tl.abs(x), tl.maximum(tl.abs(y), tl.abs(z))), 0)
    divisor = tl.where(peak > 0.0, peak, 1.0)
    a, b, c = x / divisor, y / divisor, z / divisor
    tl.store(PARTS + tile * 2, peak)
    tl.store(PARTS + tile * 2 + 1, tl.sum(a * a + b * b + c * c, 0))


@_jit
def _combine_tiles(PARTS, PEAK, SQUARES, COUNT, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    peaks = tl.load(PARTS + idx * 2, idx < COUNT, 0.0)
    sums = tl.load(PARTS + idx * 2 + 1, idx < COUNT, 0.0)
    peak = tl.max(peaks, 0)
    # Convert each partial sum to the same scale before combining. Never square raw forces.
    ratio = peaks / tl.where(peak > 0.0, peak, 1.0)
    tl.store(PEAK, peak)
    tl.store(SQUARES, tl.sum(sums * ratio * ratio, 0))


def _pack(linear, rows=96):
    # The kernels consume consecutive output tiles of 64, then 32 for a 96-wide layer.
    # Pad the encoder input to one 32-channel tile only when packing its weights.
    w = linear.weight.detach().T
    if len(w) < rows:
        w = torch.nn.functional.pad(w, (0, 0, 0, rows - len(w)))
    if w.shape[1] == 384:
        tiles = w.reshape(96, 6, 64).transpose(0, 1).contiguous()
    else:
        tiles = torch.cat((w[:, :64].reshape(-1), w[:, 64:].reshape(-1)))
    return [tiles, linear.bias.detach().float()]


def _norm(layer):
    return [layer.weight.detach().float(), layer.bias.detach().float()]


class FusedBlock:
    """Static weights and neighborhood for one captured solver instance."""

    @torch.no_grad()
    def __init__(self, network, graph, max_degree):
        n = len(graph.row_ptr) - 1
        fp32_weights = network.input_encoder[0].weight.dtype == torch.float32
        self.block = 32 if fp32_weights or n < 12000 else 64
        self.warps = 4 if fp32_weights else self.block // 16
        self.stages = 1 if fp32_weights else 3
        padded = triton.cdiv(n, self.block) * self.block
        counts = graph.row_ptr.diff()
        rows = graph.target
        slots = torch.arange(len(rows), device=rows.device) - graph.row_ptr[rows]
        # Transpose CSR for coalesced gathers. Each tile loops over its own maximum
        # degree. The sentinel n masks both missing neighbors and the final partial tile.
        neighbors = torch.full((max_degree, padded), n, device=rows.device, dtype=torch.int32)
        neighbors[slots, rows] = graph.source.int()
        degrees = torch.nn.functional.pad(counts.int(), (0, padded - n)).view(-1, self.block).amax(1)
        inverse = graph.inv_degree.flatten()
        encoder = network.input_encoder
        b = network.blocks[0]
        self.encoder = _pack(encoder[0], 32) + _pack(encoder[2])
        self.encoder += _norm(b.norm1)
        self.update = [neighbors, degrees, inverse, *_pack(b.projection), *_norm(b.norm2)]
        self.update += _pack(b.mlp[0]) + _pack(b.mlp[2], 384) + _norm(network.output_norm)

        self.hidden = torch.empty((n, 96), device=rows.device, dtype=torch.float32)
        self.values = torch.empty_like(self.hidden)
        direction = network.direction_head
        self.update += _pack(direction[0])
        self.update += [
            torch.nn.functional.pad(direction[2].weight.detach().T, (0, 13)).contiguous(),
            torch.nn.functional.pad(direction[2].bias.detach().float(), (0, 13)),
            graph.group.int(),
        ]
        scale = network.scale_head
        self.scale = [
            graph.inv_group_size,
            scale[0].weight.detach(),
            scale[0].bias.detach().float(),
            scale[2].weight.detach(),
            scale[2].bias.detach().float(),
        ]
        self.pool = self.hidden.new_empty((graph.group_count, 96))
        self.output = self.hidden.new_empty((n, 3))
        self.new_scale = self.hidden.new_empty((graph.group_count, 1))

        self.free = graph.free
        self.partials = self.hidden.new_empty((triton.cdiv(n, 256), 2)) if graph.group_count == 1 else None

    def gradient_statistics(self, forces, gradient, peak, squares):
        count = len(self.partials)
        _gradient_tiles[(count,)](forces, self.free, gradient, self.partials, len(forces), 256)
        _combine_tiles[(1,)](self.partials, peak, squares, count, triton.next_power_of_2(count))

    def __call__(self, features, log_scale):
        n = len(features)
        _encode[(triton.cdiv(n, 64),)](
            features,
            *self.encoder,
            self.hidden,
            self.values,
            n,
            features.shape[1],
            64,
            num_warps=4,
            num_stages=self.stages,
        )
        blocks = triton.cdiv(n, self.block)
        self.pool.zero_()
        _update[(blocks,)](
            self.hidden,
            self.values,
            *self.update,
            self.pool,
            self.output,
            n,
            len(self.pool) == 1,
            blocks * self.block,
            self.block,
            num_warps=self.warps,
            num_stages=self.stages,
        )
        _scale[(len(self.pool),)](self.pool, *self.scale, log_scale, self.new_scale, num_warps=4)
        return self.output, self.new_scale


def prepare_fused(network, graph, precision, backend):
    """Resolve the particle backend before the first step, with no graph-time device reads."""
    device = graph.source.device
    supported = (
        triton is not None
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and precision.value in ("fp16", "bf16", "tf32")
        and network.width == 96
        and len(network.blocks) == 1
        and network.input_size <= 32
        and graph.node_count > 0
    )
    if supported:
        degree = int(graph.row_ptr.diff().max())
        if degree <= 64:
            return FusedBlock(network, graph, degree)
    if backend == "fused":
        raise ValueError(
            "Fused NeDO deformable needs Triton on CUDA SM80+, fp16/bf16/tf32, "
            "at most 32 feature channels and at most 64 neighbors including self."
        )
    return None
