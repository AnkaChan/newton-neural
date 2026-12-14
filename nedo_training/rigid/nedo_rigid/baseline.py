# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Body-frame features and the full-inertia initial guess of NeDO rigid training."""

import numpy as np
import torch

from newton_neural._src.nedo.network import SOFT_CLIP

from .lie import quat_mul, quat_normalize, quat_rotate_inv, solve3


def soft_clip(value: torch.Tensor) -> torch.Tensor:
    return SOFT_CLIP * torch.tanh(value / SOFT_CLIP)


def body_object_ids(world, parent, child, articulation):
    """Group links of each Newton articulation; each unattached body gets its own ID."""
    labels = -1 - np.arange(len(world))
    if articulation is not None:
        # A root link can occur only as a parent. Child membership takes precedence.
        for indices in (parent, child):
            valid = (indices >= 0) & (articulation >= 0)
            labels[indices[valid]] = articulation[valid]
    _, groups = np.unique(np.stack((world, labels), axis=1), axis=0, return_inverse=True)
    return groups.reshape(-1)


def baseline_features(gradient, history, kinematic, object_ids, object_count):
    """Two RMS values per object; each of the three slots stores its own normalized step."""
    gradient = gradient.detach().masked_fill(kinematic[:, None], 0)
    triples = gradient.reshape(-1, 2, 3)
    # Scale before squaring, since late stiff-contact gradients can exceed sqrt(float max).
    index = object_ids[:, None].expand(-1, 2)
    peaks = triples.new_zeros((object_count, 2))
    peaks.scatter_reduce_(0, index, triples.abs().amax(-1), reduce="amax")
    divisor = torch.where(peaks > 0, peaks, 1)[object_ids]
    scaled = triples / divisor[:, :, None]
    sums = torch.zeros_like(peaks).index_add_(0, object_ids, scaled.square().sum(-1))
    counts = gradient.new_zeros(object_count).index_add_(0, object_ids, (~kinematic).to(gradient.dtype))
    rms = peaks * (sums / (3 * counts.clamp_min(1))[:, None]).sqrt()
    rms = rms[object_ids].clamp_min(torch.finfo(gradient.dtype).tiny).repeat_interleave(3, dim=-1)

    slots = torch.cat((history.last_gradient, history.last_update), dim=-1)
    if history.older is not None:
        slots = torch.cat((slots, history.older), dim=-1)
    channels = [soft_clip(gradient / rms)]
    for slot in slots.split(12, dim=-1):
        previous_gradient, normalized_step = slot.split(6, dim=-1)
        channels.extend((soft_clip(previous_gradient / rms), soft_clip(normalized_step)))
    return torch.cat(channels, dim=-1).masked_fill(kinematic[:, None], 0), gradient


def full_inertia_pose(model, q, omega, target_x, target_q, h, gravity=None):
    """Newton VBD's semi-implicit free motion, with a body-frame angular increment."""
    acceleration = model.gravity[model.world] if gravity is None else gravity
    angular_momentum = (model.inertia @ omega.unsqueeze(-1)).squeeze(-1)
    torque = -torch.linalg.cross(omega, angular_momentum)
    if model.body_wrench is not None:
        mass = torch.where(model.kinematic, 1, model.mass)
        acceleration = acceleration + model.body_wrench[:, :3] / mass[:, None]
        torque = torque + quat_rotate_inv(q, model.body_wrench[:, 3:])
    alpha = solve3(model.inertia, torque)
    half_turn = 0.5 * h * (omega + h * alpha)
    increment = torch.cat((half_turn, torch.ones_like(h)), dim=-1)
    predicted_q = quat_normalize(quat_mul(q, increment))
    moving = ~model.kinematic[:, None]
    return (
        torch.where(moving, target_x + h.square() * acceleration, target_x),
        torch.where(moving, predicted_q, target_q),
    )
