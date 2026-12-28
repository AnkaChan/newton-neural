# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test maximal solver features on the reduced joint network, keeping the native acceleration objective."""

import torch
from torch import nn


def configure_transfer(
    net, *, radial=False, raw_feedback=False, joint_scale=False, ring=False, history=3, raw_log=False
):
    """Expand a component model or the local F5 sender with zero-initialized feature columns."""
    meta = net.metadata
    component = meta["version"] == 12 and meta["hierarchy"] == "component" and history in (3, 6)
    local = meta["version"] == 11 and ring and joint_scale and raw_feedback and raw_log and radial and history == 3
    if not (component or local):
        raise ValueError("Transfer requires a G2 component model or the three-slot local F5 sender")
    extra = 2 + 12 * (history - 3)
    enc = net.input_encoder[0]
    enc.weight = nn.Parameter(nn.functional.pad(enc.weight.detach(), (0, extra)))
    enc.in_features = net.input_size = 50 + extra
    meta.update(
        version=13,
        layout=(net.input_size, *meta["layout"][1:]),
        transfer={
            "radial": radial,
            "raw_feedback": raw_feedback,
            "joint_scale": joint_scale,
            "ring": ring,
            "history": history,
        },
        log_rms=True,
        normalization="joint_neighborhood" if ring else "articulation",
        scale_feedback="ln(s)" if raw_feedback else meta["scale_feedback"],
        scale_scope="joint" if joint_scale else "embodiment",
    )

    if raw_log:
        meta["transfer"]["raw_log"] = True


def bind_transfer(opt):
    """Build maps only for real DoFs. An active unit is one joint and one physical channel."""
    device = opt.log.device
    params = opt.weights.metadata["transfer"]
    batch, nv = opt.history.shape[:2]
    h = params["history"]
    opt.history = opt.log.new_zeros(batch, nv, h, 2)
    for e in opt.embodiments:
        e.history = opt.history[:, e._vstart : e._vstart + e.nv]
    opt.padded = opt.log.new_zeros(batch, opt.nodes * 6, 1 + 2 * h)
    opt.rms_threshold = opt.log.new_tensor([1e-3, 1e-4])
    if params["joint_scale"]:
        keys = opt.slots // 3
        opt._selection, opt.scale_groups = torch.unique(keys, sorted=True, return_inverse=True)
        opt.log = opt.log.new_zeros(batch, len(opt._selection))
    if params["ring"]:
        # For each destination, include every active tangent coordinate of its joint and its immediate neighbors.
        src, dst = zip(*opt.edges, strict=True)
        incidence = opt.log.new_zeros(opt.nodes, opt.nodes)
        incidence[list(dst), list(src)] = 1
        mask = opt.features[0, :, 42:48].reshape(opt.nodes, 2, 3).sum(2)
        opt.ring_counts = incidence @ mask
        opt.ring_src = torch.tensor(src, device=device)
        opt.ring_dst = torch.tensor(dst, device=device)


def soft_rms(opt, g):
    """Compute one per-unit RMS per joint, then gather the appropriate divisor per active DoF."""
    b = g.shape[0]
    if opt.weights.metadata["transfer"]["ring"]:
        triples = g.new_zeros(b, 6 * opt.nodes).index_copy_(1, opt.slots, g).view(b, opt.nodes, 2, 3)
        src = triples.index_select(1, opt.ring_src)
        peak = g.new_zeros(b, opt.nodes, 2)
        peak.index_reduce_(1, opt.ring_dst, src.abs().amax(-1), "amax")
        scaled = src / torch.where(peak > 0, peak, 1).index_select(1, opt.ring_dst).unsqueeze(-1)
        sums = torch.zeros_like(peak).index_add_(1, opt.ring_dst, scaled.square().sum(-1))
        present = opt.ring_counts > 0
        rms = peak * (sums / opt.ring_counts.clamp_min(1)).sqrt()
    else:
        z = g.new_zeros(b, len(opt.counts))
        peak = z.scatter_reduce(1, opt.groups, g.abs(), "amax")
        scaled = g / torch.where(peak > 0, peak, 1).gather(1, opt.groups)
        rms = peak * (z.scatter_add(1, opt.groups, scaled.square()) / opt.counts).sqrt()
        rms = rms.view(b, -1, 2).index_select(1, opt.tree_ids)
        present = opt.active_units.view(-1, 2).index_select(0, opt.tree_ids)
    soft = torch.hypot(rms, opt.rms_threshold)
    value = rms.clamp_min(torch.finfo(rms.dtype).tiny) if opt.transfer.get("raw_log") else soft
    log_feature = torch.where(present, 10 * torch.tanh(value.log10() / 10), 0.0)
    return soft.flatten(1).index_select(1, opt.slots // 3), log_feature


def encode_transfer(opt, gradient):
    """Use one current soft denominator for all gradient slots. Past realized directions have no units."""
    params = opt.weights.metadata["transfer"]
    b = len(gradient)
    rms, magnitude = soft_rms(opt, gradient)
    previous = opt.log.detach()
    if not params["raw_feedback"]:
        previous = 10 * torch.tanh(previous / 10)
    size = opt.nodes if params["joint_scale"] else len(opt.embodiments)
    feedback = previous.new_zeros(b, 2 * size).index_copy_(1, opt._selection, previous).view(b, size, 2)
    if not params["joint_scale"]:
        feedback = feedback.index_select(1, opt.tree_ids)
    pairs = torch.stack((opt.history[..., 0] / rms.unsqueeze(-1), opt.history[..., 1]), -1)
    values = torch.cat(((gradient / rms).unsqueeze(-1), pairs.flatten(2)), 2)
    opt.padded.index_copy_(1, opt.slots, 10 * torch.tanh(values / 10))
    flat = opt.padded.view(b, opt.nodes, 6, -1).transpose(2, 3).flatten(2)
    opt.features[:, :, :42].copy_(flat[:, :, :42])
    opt.features[:, :, 48:50].copy_(feedback)
    opt.features[:, :, 50:52].copy_(magnitude)
    opt.features[:, :, 52:].copy_(flat[:, :, 42:])


def radial_direction(logits, mask):
    """Apply radial asinh after masking. At zero its derivative is exactly the identity on active coordinates."""
    x = (logits * mask).unflatten(-1, (2, 3))
    r = x.norm(dim=-1, keepdim=True)
    safe = torch.where(r > 0, r, 1)
    return (x * torch.where(r > 0, torch.asinh(r) / safe, 1)).flatten(-2)
