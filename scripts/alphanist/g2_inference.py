# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the frozen AlphaNIST G2 network on the fixed 13-joint scene during CUDA graph replay."""

import torch
import triton
import triton.language as tl
import warp as wp
from fast_inference import _coordinates
from triton.language.extra.cuda import libdevice


@wp.kernel(enable_backward=False)
def _sparse_forces(
    ne: wp.array[int],
    nf: wp.array[int],
    nefc: wp.array[int],
    rownnz: wp.array2d[int],
    rowadr: wp.array2d[int],
    colind: wp.array3d[int],
    jac: wp.array3d[float],
    diagonal: wp.array2d[float],
    aref: wp.array2d[float],
    friction: wp.array2d[float],
    mass_rowadr: wp.array[int],
    mass_col: wp.array[int],
    mass_adr: wp.array[int],
    mass: wp.array2d[float],
    acceleration: wp.array2d[float],
    ma: wp.array2d[float],
    constraint: wp.array2d[float],
):
    # Only Ma and J.T @ force are live between direct iterations. The final
    # native evaluation publishes all row states and forces before integration.
    world, lane = wp.tid()
    if lane < 33:
        product = float(0.0)
        for k in range(mass_rowadr[lane], mass_rowadr[lane + 1]):
            product += mass[world, mass_adr[k]] * acceleration[world, mass_col[k]]
        ma[world, lane] = product
    for row in range(lane, wp.min(nefc[world], diagonal.shape[1]), wp.block_dim()):
        start = rowadr[world, row]
        end = start + rownnz[world, row]
        product = float(0.0)
        for k in range(start, end):
            product += jac[world, 0, k] * acceleration[world, colind[world, 0, k]]
        residual = product - aref[world, row]
        # Equality rows are bilateral. Friction loss saturates, and all
        # remaining rows are unilateral for the demo's pyramidal cone.
        force = -diagonal[world, row] * residual
        if row >= ne[world]:
            if row < ne[world] + nf[world]:
                limit = friction[world, row]
                force = wp.clamp(force, -limit, limit)
            elif residual >= 0.0:
                continue
        if force != 0.0:
            for k in range(start, end):
                wp.atomic_add(constraint, world, colind[world, 0, k], jac[world, 0, k] * force)


def refresh_sparse(solver):
    m, d = solver.mjw_model, solver.mjw_data
    efc = d.efc
    d.qfrc_constraint.zero_()
    wp.launch(
        _sparse_forces,
        dim=(d.nworld, 128),
        block_dim=128,
        inputs=[
            d.ne,
            d.nf,
            d.nefc,
            efc.J_rownnz,
            efc.J_rowadr,
            efc.J_colind,
            efc.J,
            efc.D,
            efc.aref,
            efc.frictionloss,
            m.M_mulm_rowadr,
            m.M_mulm_col,
            m.M_mulm_madr,
            d.M,
            d.qacc,
            efc.Ma,
            d.qfrc_constraint,
        ],
        device=solver.device,
    )


@triton.jit
def _rotate(w, x, y, z, a, b, c):
    u = 2.0 * (y * c - z * b)
    v = 2.0 * (z * a - x * c)
    t = 2.0 * (x * b - y * a)
    return a + w * u + (y * t - z * v), b + w * v + (z * u - x * t), c + w * t + (x * v - y * u)


@triton.jit
def _carry(Qpos, Previous, History):
    # One warp owns the old and new frame for all six angular history channels.
    world, root = tl.program_id(0), tl.program_id(1)
    skip = tl.where(root >= 2, 9, 0)
    current = Qpos + world * 37 + root * 7 + skip + 3
    previous = Previous + world * 16 + root * 4
    h = History + (world * 33 + root * 6 + skip + 3) * 6
    j = tl.arange(0, 8)
    a = tl.load(h + j, j < 6, 0.0)
    b = tl.load(h + 6 + j, j < 6, 0.0)
    c = tl.load(h + 12 + j, j < 6, 0.0)
    a, b, c = _rotate(tl.load(previous), tl.load(previous + 1), tl.load(previous + 2), tl.load(previous + 3), a, b, c)
    w, x, y, z = tl.load(current), tl.load(current + 1), tl.load(current + 2), tl.load(current + 3)
    a, b, c = _rotate(-w, x, y, z, a, b, c)
    tl.store(h + j, a, j < 6)
    tl.store(h + 6 + j, b, j < 6)
    tl.store(h + 12 + j, c, j < 6)
    tl.store(previous, w)
    tl.store(previous + 1, x)
    tl.store(previous + 2, y)
    tl.store(previous + 3, z)


@triton.jit
def _pack(Ma, Smooth, Constraint, History, Log, Features):
    # One warp per tree. A free root uses all six slots of one joint. Franka
    # uses slot 3 for each hinge and slot 0 for each finger slide.
    w, owner = tl.program_id(0), tl.program_id(1)
    local = tl.arange(0, 16)
    dof, linear, valid = _coordinates(owner, local)
    offset = w * 33 + dof
    g = (
        tl.load(Ma + offset, valid, 0.0)
        - tl.load(Smooth + offset, valid, 0.0)
        - tl.load(Constraint + offset, valid, 0.0)
    )
    lp = tl.max(tl.where(linear, tl.abs(g), 0.0), 0)
    ap = tl.max(tl.where(linear, 0.0, tl.abs(g)), 0)
    tiny = 1.1754943508222875e-38
    peak = tl.maximum(tl.where(linear, lp, ap), tiny)
    scaled = tl.div_rn(g, peak)
    l2 = tl.sum(tl.where(linear, scaled * scaled, 0.0), 0) / tl.where(owner == 2, 2.0, 3.0)
    a2 = tl.sum(tl.where(linear, 0.0, scaled * scaled), 0) / tl.where(owner == 2, 7.0, 3.0)
    rms = tl.maximum(peak * tl.sqrt(tl.where(linear, l2, a2)), tiny)
    first = w * 13 + owner + tl.where(owner > 2, 8, 0)
    node = first + tl.where(owner == 2, local, 0)
    slot = tl.where(owner == 2, tl.where(linear, 0, 3), local)
    row = Features + node * 64
    for channel in tl.static_range(7):
        if channel == 0:
            x = g
        else:
            x = tl.load(History + offset * 6 + channel - 1, valid, 0.0)
        if channel == 0 or channel % 2 == 1:
            x = tl.div_rn(x, rms)
        tl.store(row + channel * 6 + slot, 10.0 * libdevice.tanh(x / 10.0), valid)
    for unit in tl.static_range(2):
        log = tl.load(Log + w * 10 + owner * 2 + unit)
        tl.store(row + 48 + unit, 10.0 * libdevice.tanh(log / 10.0), valid & ((owner == 2) | (local == 0)))


@triton.jit
def _linear16(X, W, Bias, Out, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, ACT: tl.constexpr):
    # Widths are multiples of 32. Wrap the last partial tile on reads and
    # mask its stores. Keep the product in FP32 through activation.
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 32)
    value = tl.full((64, 64), 0.0, tl.float32)
    for block in range(K // 32):
        x = tl.load(X + (rows[:, None] % M) * K + block * 32 + k[None, :])
        w = tl.load(W + (cols[:, None] % N) * K + block * 32 + k[None, :])
        value = tl.dot(x, tl.trans(w), value)
    if ACT != "none":
        value += tl.load(Bias + cols % N)[None, :]
        if ACT == "gelu":
            value = 0.5 * value * (1.0 + tl.erf(value * 0.7071067811865476))
        else:
            value = value * tl.sigmoid(value)
    tl.store(Out + rows[:, None] * N + cols[None, :], value, (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _activate(X, Bias, SIZE: tl.constexpr, WIDTH: tl.constexpr, GELU: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    mask = i < SIZE
    x = tl.load(X + i, mask, 0.0).to(tl.float32) + tl.load(Bias + i % WIDTH, mask, 0.0)
    if GELU:
        x = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
    else:
        x = x * tl.sigmoid(x)
    tl.store(X + i, x, mask)


@triton.jit
def _norm(
    X,
    Bias,
    Residual,
    Gain,
    Shift,
    Out,
    FIRST: tl.constexpr,
    LAST: tl.constexpr,
    LATENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    mask = j < LATENT
    i = row * LATENT + j
    x = tl.load(X + i, mask, 0.0).to(tl.float32) + tl.load(Bias + j, mask, 0.0)
    if not FIRST:
        x += tl.load(Residual + i, mask, 0.0)
    if not LAST:
        tl.store(Residual + i, x, mask)
    centered = tl.where(mask, x - tl.sum(x, 0) / LATENT, 0.0)
    inv = tl.rsqrt(tl.sum(centered * centered, 0) / LATENT + 1.0e-5)
    y = (centered * inv) * tl.load(Gain + j, mask, 0.0) + tl.load(Shift + j, mask, 0.0)
    tl.store(Out + i, y, mask)


@triton.jit
def _mean(X, Neighbors, InvDegree, Out, DEGREE: tl.constexpr, LATENT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0.0, tl.float32)
    for k in tl.static_range(DEGREE):
        src = tl.load(Neighbors + (row % 13) * DEGREE + k)
        idx = ((row // 13) * 13 + src) * LATENT + j
        total += tl.load(X + idx, (j < LATENT) & (src >= 0), 0.0)
    tl.store(Out + row * LATENT + j, total * tl.load(InvDegree + row), j < LATENT)


@triton.jit
def _pool(X, Out, LATENT: tl.constexpr, BLOCK: tl.constexpr):
    w, owner = tl.program_id(0), tl.program_id(1)
    first = w * 13 + owner + tl.where(owner > 2, 8, 0)
    j = tl.arange(0, BLOCK)
    result = tl.load(X + first * LATENT + j, j < LATENT, 0.0).to(tl.float32)
    if owner == 2:
        for i in tl.static_range(1, 9):
            result += tl.load(X + (first + i) * LATENT + j, j < LATENT, 0.0).to(tl.float32)
        result = result / 9.0
    tl.store(Out + (w * 5 + owner) * LATENT + j, result, j < LATENT)


@triton.jit
def _head(X, Bias, Weight, Shift, Out, WIDTH: tl.constexpr, LATENT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    x = tl.load(X + row * LATENT + j, j < LATENT, 0.0).to(tl.float32) + tl.load(Bias + j, j < LATENT, 0.0)
    x = x * tl.sigmoid(x)
    for k in tl.static_range(WIDTH):
        y = tl.sum(x * tl.load(Weight + k * LATENT + j, j < LATENT, 0.0), 0)
        tl.store(Out + row * WIDTH + k, y + tl.load(Shift + k))


@triton.jit
def _apply(Direction, Log, Acc, Ma, Smooth, Constraint, History, Slots, Groups, B: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    mask = i < B * 33
    slot = tl.load(Slots + i % 33)
    group = tl.load(Groups + i % 33)
    scale = libdevice.exp(tl.load(Log + (i // 33) * 10 + group, mask, 0.0))
    direction = tl.load(Direction + (i // 33) * 78 + slot, mask, 0.0)
    old = tl.load(Acc + i, mask, 0.0)
    new = old + libdevice.tanh(direction) * scale
    tl.store(Acc + i, new, mask)
    g = tl.load(Ma + i, mask, 0.0) - tl.load(Smooth + i, mask, 0.0) - tl.load(Constraint + i, mask, 0.0)
    h = History + i * 6
    for j in tl.static_range(3, -1, -1):
        tl.store(h + j + 2, tl.load(h + j, mask, 0.0), mask)
    tl.store(h, g, mask)
    tl.store(h + 1, tl.div_rn(new - old, scale), mask)


def _linear(x, weight, out, bias=None, activation="none"):
    m, k = x.shape
    n = out.shape[1]
    if x.dtype == torch.float16:
        _linear16[(triton.cdiv(m, 64), triton.cdiv(n, 64))](x, weight, bias, out, m, k, n, activation, num_stages=3)
    else:
        torch.mm(x, weight.mT, out=out)
        if bias is not None:
            _activate[(triton.cdiv(out.numel(), 1024),)](out, bias, out.numel(), n, activation == "gelu")


class FrozenG2:
    """Bind a direct G2 checkpoint and preallocate storage for the graph block and both heads."""

    def __init__(self, solver, net, precision):
        self.net = net
        self.acc = solver._acceleration
        data = solver.mjw_data
        self.forces = tuple(wp.to_torch(t) for t in (data.efc.Ma, data.qfrc_smooth, data.qfrc_constraint))
        self.batch = b = len(self.acc)
        p = net.weights
        if p.metadata["version"] not in (10, 11) or net.nodes != 13 or net.log.shape != (b, 10):
            raise ValueError("Expected an AlphaNIST version 10 or 11 direct G2 checkpoint")
        if precision == "fp16" and (p.width % 32 or p.mlp_width % 32):
            raise ValueError("FP16 requires latent and MLP widths divisible by 32")
        self.block_width = triton.next_power_of_2(p.width)
        for t in (self.acc, *self.forces):
            if t.shape != (b, 33) or not t.is_contiguous() or t.dtype != torch.float32 or not t.is_cuda:
                raise ValueError("Expected contiguous CUDA FP32 [world, 33] physics arrays")
        dtype = {"fp32": torch.float32, "fp16": torch.float16}[precision]
        block = p.blocks[0]
        self.features = torch.nn.functional.pad(net.features, (0, 14)).flatten(0, 1).to(dtype)
        layers = (
            p.input_encoder[2],
            block.projection,
            block.mlp[0],
            block.mlp[2],
            p.direction_head[0],
            p.scale_head[0],
        )
        self.encoder = torch.nn.functional.pad(p.input_encoder[0].weight.detach(), (0, 14)).to(dtype)
        self.matrices = [layer.weight.detach().to(dtype) for layer in layers]
        self.hidden = self.features.new_empty(b * 13, p.width)
        self.normalized = torch.empty_like(self.hidden)
        self.residual = self.acc.new_empty(b * 13, p.width)
        self.sender = None
        if p.metadata.get("sender_decoder"):
            self.sender = tuple(p.sender_decoder[i].weight.detach().to(dtype) for i in (0, 2))
            self.encoded = torch.empty_like(self.residual)
        self.neighbor_input = torch.empty_like(self.residual)
        self.wide = self.features.new_empty(b * 13, p.mlp_width)
        self.pooled = self.features.new_empty(b * 5, p.width)
        self.direction = self.acc.new_empty(b * 13, 6)
        self.frames = self.acc.new_zeros(b, 4, 4)
        self.frames[:, :, 0] = 1.0
        self.grid = (b, 5)
        self.rows = (b * 13,)
        # Gather the same edges as the training scatter, in the same order.
        neighbors = [[src for src, dst in net.edges if dst == j] for j in range(net.nodes)]
        degree = max(map(len, neighbors))
        self.neighbors = torch.tensor(
            [row + [-1] * (degree - len(row)) for row in neighbors], dtype=torch.int32, device=self.acc.device
        )

    def initialize(self, qpos):
        if qpos.shape != (self.batch, 37) or not qpos.is_contiguous():
            raise ValueError("Expected contiguous AlphaNIST positions")
        _carry[(self.batch, 4)](qpos, self.frames, self.net.history, num_warps=1, enable_fp_fusion=False)

    def pack(self):
        _pack[self.grid](
            *self.forces, self.net.history, self.net.log, self.features, num_warps=1, enable_fp_fusion=False
        )

    def network(self):
        p = self.net.weights
        width, tile = p.width, self.block_width
        block = p.blocks[0]
        encode, _, _, _, direction, scale = self.matrices
        x, y = self.hidden, self.normalized
        _linear(self.features, self.encoder, x, p.input_encoder[0].bias, "silu")
        _linear(x, encode, y)
        _norm[self.rows](
            y,
            p.input_encoder[2].bias,
            self.residual,
            block.norm1.weight,
            block.norm1.bias,
            self.neighbor_input,
            True,
            False,
            width,
            tile,
            num_warps=1,
        )
        if self.sender is not None:
            # Keep the original receiver residual while the scale branch uses its own scratch space.
            self.encoded.copy_(self.residual)
        self._graph_block(self.residual)
        _pool[self.grid](y, self.pooled, width, tile, num_warps=1)
        if self.sender is not None:
            # Transform each joint once. All outgoing edges, including self edges, read the same row.
            first, second = self.sender
            x.copy_(self.encoded)
            _linear(x, first, y, p.sender_decoder[0].bias, "silu")
            _linear(y, second, x)
            _norm[self.rows](
                x,
                p.sender_decoder[2].bias,
                self.encoded,
                block.norm1.weight,
                block.norm1.bias,
                self.neighbor_input,
                True,
                True,
                width,
                tile,
                num_warps=1,
            )
            self._graph_block(self.encoded)
        for data, weight, head, output in (
            (y, direction, p.direction_head, self.direction),
            (self.pooled, scale, p.scale_head, self.net.log),
        ):
            _linear(data, weight, x[: len(data)])
            _head[(len(data),)](
                x, head[0].bias, head[2].weight, head[2].bias, output, head[2].out_features, width, tile, num_warps=1
            )

    def _graph_block(self, residual):
        """Aggregate normalized messages and apply the shared residual block."""
        p = self.net.weights
        width, tile = p.width, self.block_width
        block = p.blocks[0]
        _, project, up, down, _, _ = self.matrices
        x, y = self.hidden, self.normalized
        _mean[self.rows](
            self.neighbor_input,
            self.neighbors,
            self.net.inv_degree,
            y,
            self.neighbors.shape[1],
            width,
            tile,
            num_warps=1,
        )
        _linear(y, project, x)
        _norm[self.rows](
            x,
            block.projection.bias,
            residual,
            block.norm2.weight,
            block.norm2.bias,
            y,
            False,
            False,
            width,
            tile,
            num_warps=1,
        )
        _linear(y, up, self.wide, block.mlp[0].bias, "gelu")
        _linear(self.wide, down, x)
        _norm[self.rows](
            x,
            block.mlp[2].bias,
            residual,
            p.output_norm.weight,
            p.output_norm.bias,
            y,
            False,
            True,
            width,
            tile,
            num_warps=1,
        )

    def apply(self):
        _apply[(triton.cdiv(self.batch * 33, 128),)](
            self.direction,
            self.net.log,
            self.acc,
            *self.forces,
            self.net.history,
            self.net.slots,
            self.net.scale_groups,
            self.batch,
            enable_fp_fusion=False,
        )

    def step(self, solver):
        if solver.mjw_model.is_sparse:
            refresh_sparse(solver)
        else:
            solver._refresh_constraints()
        self.pack()
        self.network()
        self.apply()
