# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run frozen AlphaNIST owners in one batch while MJWarp couples all 33 coordinates."""

import math

import torch
import triton
import triton.language as tl
import warp as wp
from embodied import DirectSolver
from triton.language.extra.cuda import libdevice


@triton.jit
def _coordinates(owner, local):
    # Four free bodies surround the nine Franka DOFs in the native tangent vector.
    robot = owner == 2
    index = owner * 6 + tl.where(owner > 2, 3, 0) + local
    linear = tl.where(robot, local >= 7, local < 3)
    return index, linear, local < tl.where(robot, 9, 6)


_LOG_START = tl.constexpr(math.log(1e-4))
_LOG_TEN = tl.constexpr(math.log(10))


@triton.jit
def _pack(
    Ma,
    Smooth,
    Constraint,
    History,
    Log,
    Features,
    B: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    LOG_RMS: tl.constexpr,
    PREVIOUS_SCALE: tl.constexpr,
):
    owner = tl.program_id(1)
    w = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[:, None]
    col = tl.arange(0, 64)[None, :]
    index, linear, active = _coordinates(owner, col // 7)
    channel = col % 7
    valid = (w < B) & active
    offset = w * 33 + index
    g = (
        tl.load(Ma + offset, valid, 0.0)
        - tl.load(Smooth + offset, valid, 0.0)
        - tl.load(Constraint + offset, valid, 0.0)
    )
    # One lane per DOF contributes to each reduction. Scale first to avoid squaring large gradients.
    lin = linear & (channel == 0)
    ang = (~linear) & (channel == 0)
    lp = tl.max(tl.where(lin, tl.abs(g), 0.0), 1)
    ap = tl.max(tl.where(ang, tl.abs(g), 0.0), 1)
    peak = tl.maximum(tl.where(linear, lp[:, None], ap[:, None]), 1.1754943508222875e-38)
    scaled = tl.div_rn(g, peak)
    l2 = tl.sum(tl.where(lin, scaled * scaled, 0.0), 1) / tl.where(owner == 2, 2.0, 3.0)
    a2 = tl.sum(tl.where(ang, scaled * scaled, 0.0), 1) / tl.where(owner == 2, 7.0, 3.0)
    rms = tl.maximum(peak * tl.sqrt(tl.where(linear, l2[:, None], a2[:, None])), 1.1754943508222875e-38)
    past = tl.load(History + offset * 6 + channel - 1, valid & (channel > 0), 0.0)
    value = tl.where(channel == 0, g, past)
    value = tl.where((channel > 0) & (channel % 2 == 0), value, tl.div_rn(value, rms))
    row = Features + (owner * B + w) * WIDTH
    tl.store(row + col, 10.0 * libdevice.tanh(value / 10.0), w < B)
    if WIDTH == 128:
        if LOG_RMS:
            magnitude = tl.where(col == 0, (lp * tl.sqrt(l2))[:, None], (ap * tl.sqrt(a2))[:, None])
            extras = 10.0 * libdevice.tanh(libdevice.log10(magnitude) / 10.0)
            extras = tl.where(col < 2, extras, 0.0)
        else:
            extras = 0.0
        if PREVIOUS_SCALE:
            enabled = (col == 2) | (col == 3)
            incoming = tl.load(Log + w * 10 + owner * 2 + col - 2, (w < B) & enabled, 0.0)
            decades = tl.div_rn(incoming - _LOG_START, _LOG_TEN)
            extras = tl.where(enabled, 10.0 * libdevice.tanh(decades / 10.0), extras)
        tl.store(row + 64 + col, extras, w < B)


@triton.jit
def _norm(X, Bias, Residual, Gain, Shift, Out, FIRST: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 128)
    i = row * 96 + j
    param = (row // B) * 96 + j
    mask = j < 96
    x = tl.load(X + i, mask, 0.0).to(tl.float32) + tl.load(Bias + param, mask, 0.0)
    if FIRST:
        x = x * tl.sigmoid(x)
        tl.store(Residual + i, x, mask)
    else:
        x += tl.load(Residual + i, mask, 0.0)
    mean = tl.sum(x, 0) / 96.0
    centered = tl.where(mask, x - mean, 0.0)
    inv = tl.rsqrt(tl.sum(centered * centered, 0) / 96.0 + 1.0e-5)
    y = (centered * inv) * tl.load(Gain + param, mask, 0.0) + tl.load(Shift + param, mask, 0.0)
    tl.store(Out + i, y, mask)


@triton.jit
def _gelu(X, Bias, B: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 256)
    i = row * 256 + j
    x = tl.load(X + i).to(tl.float32) + tl.load(Bias + (row // B) * 256 + j)
    tl.store(X + i, 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476)))


@triton.jit
def _advance_log(logs, prediction):
    response = libdevice.log1p(libdevice.log1p(tl.abs(prediction)))
    return logs + tl.where(prediction >= 0.0, response, -response)


@triton.jit
def _apply(
    Out,
    Bias,
    Log,
    A,
    Dt,
    Ma,
    Smooth,
    Constraint,
    History,
    B: tl.constexpr,
    NDT: tl.constexpr,
    BLOCK: tl.constexpr,
    ABSOLUTE: tl.constexpr,
):
    owner = tl.program_id(1)
    w = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = (owner * B + w) * 16
    log = Log + w * 10 + owner * 2
    dt = tl.load(Dt + w % NDT, w < B, 1.0)
    dt2 = dt * dt
    raw_l = tl.load(Out + row + 9, w < B, 0.0).to(tl.float32) + tl.load(Bias + owner * 16 + 9)
    raw_a = tl.load(Out + row + 10, w < B, 0.0).to(tl.float32) + tl.load(Bias + owner * 16 + 10)
    if ABSOLUTE:
        l, a = raw_l, raw_a
    else:
        l = _advance_log(tl.load(log, w < B, 0.0), raw_l)
        a = _advance_log(tl.load(log + 1, w < B, 0.0), raw_a)
    tl.store(log, l, w < B)
    tl.store(log + 1, a, w < B)

    local = tl.arange(0, 16)[None, :]
    index, linear, active = _coordinates(owner, local)
    valid = (w[:, None] < B) & active
    offset = w[:, None] * 33 + index
    scale = tl.exp(tl.where(linear, l[:, None], a[:, None]))
    direction = tl.load(Out + row[:, None] + local, valid, 0.0).to(tl.float32) + tl.load(Bias + owner * 16 + local)
    old = tl.load(A + offset, valid, 0.0)
    new = old + tl.div_rn(libdevice.tanh(direction) * scale, dt2[:, None])
    tl.store(A + offset, new, valid)
    # Store the realized FP32 displacement, including rounding at the current acceleration.
    h = History + offset * 6
    for j in tl.static_range(3, -1, -1):
        tl.store(h + j + 2, tl.load(h + j, valid, 0.0), valid)
    g = (
        tl.load(Ma + offset, valid, 0.0)
        - tl.load(Smooth + offset, valid, 0.0)
        - tl.load(Constraint + offset, valid, 0.0)
    )
    tl.store(h, g, valid)
    tl.store(h + 1, tl.div_rn((new - old) * dt2[:, None], scale), valid)


class FrozenStep:
    """Bind all views and scratch storage once before the physics graph is captured."""

    def __init__(self, solver, net, precision):
        self.net = net
        self.acc = solver._acceleration
        self.dt = wp.to_torch(solver.mjw_model.opt.timestep)
        data = solver.mjw_data
        self.forces = tuple(wp.to_torch(t) for t in (data.efc.Ma, data.qfrc_smooth, data.qfrc_constraint))
        self.batch = b = len(self.acc)
        if net.inertia or net.weights.metadata["layout"] not in ((64, 96, 256, 96, 16), (128, 96, 256, 96, 16)):
            raise ValueError("Expected the plain 96-wide checkpoint")
        for t in (self.acc, *self.forces):
            if t.shape != (b, 33) or not t.is_contiguous() or t.dtype != torch.float32 or not t.is_cuda:
                raise ValueError(f"Expected contiguous CUDA FP32 [world, 33], got {t.shape} with stride {t.stride()}")
        if self.dt.numel() not in (1, b) or not self.dt.is_contiguous() or self.dt.dtype != torch.float32:
            raise ValueError("Expected one FP32 timestep or one per world")
        dtype = {"fp32": torch.float32, "fp16": torch.float16}[precision]
        p = net.weights
        self.matrices = [layer.weight.detach().to(dtype).mT for layer in (p.encoder, p.up, p.down, p.decoder)]
        self.features = net.features.to(dtype)
        self.hidden = self.features.new_empty(5, b, 96)
        self.residual = self.acc.new_empty(5, b, 96)
        self.normalized = torch.empty_like(self.hidden)
        self.wide = self.features.new_empty(5, b, 256)
        self.output = self.features.new_empty(5, b, 16)
        self.grid = (triton.cdiv(b, 16), 5)

    def initialize(self, qpos):
        self.net.initialize(qpos)

    def pack(self):
        _pack[self.grid](
            *self.forces,
            self.net.history,
            self.net.log,
            self.features,
            self.batch,
            16,
            self.features.shape[-1],
            self.net.log_rms,
            self.net.previous_scale,
            enable_fp_fusion=False,
        )

    def network(self):
        p = self.net.weights
        encoder, up, down, decoder = self.matrices
        rows = (self.batch * 5,)
        torch.bmm(self.features, encoder, out=self.hidden)
        _norm[rows](
            self.hidden,
            p.encoder.bias,
            self.residual,
            p.norm.gain,
            p.norm.bias,
            self.normalized,
            True,
            self.batch,
            num_warps=1,
        )
        torch.bmm(self.normalized, up, out=self.wide)
        _gelu[rows](self.wide, p.up.bias, self.batch, num_warps=2)
        torch.bmm(self.wide, down, out=self.hidden)
        _norm[rows](
            self.hidden,
            p.down.bias,
            self.residual,
            p.output_norm.gain,
            p.output_norm.bias,
            self.normalized,
            False,
            self.batch,
            num_warps=1,
        )
        torch.bmm(self.normalized, decoder, out=self.output)

    def apply(self):
        # One warp reads and updates each log tile. Multiple warps could read a log after its update.
        _apply[self.grid](
            self.output,
            self.net.weights.decoder.bias,
            self.net.log,
            self.acc,
            self.dt,
            *self.forces,
            self.net.history,
            self.batch,
            self.dt.numel(),
            16,
            self.net.absolute_scale,
            num_warps=1,
            enable_fp_fusion=False,
        )


class FusedSolver(DirectSolver):
    """Skip intermediate scalar energy reductions for direct steps with no line search."""

    frozen = None
    step_type = FrozenStep

    def _refresh_iteration(self):
        self._refresh_constraints()

    def _iterate(self, optimizer, rejections, *, trainer=None, observer=None):
        if trainer is not None or observer is not None:
            raise ValueError("Frozen inference cannot train or run per-iteration audits")
        if self.frozen is None:
            self.frozen = self.step_type(self, optimizer, optimizer.inference_precision)
        self._start(self.frozen)
        for _ in range(self.neural_iterations):
            self._refresh_iteration()
            self.frozen.pack()
            self.frozen.network()
            self.frozen.apply()
        self._objective()
        self.mjw_data.solver_niter.fill_(self.neural_iterations)
