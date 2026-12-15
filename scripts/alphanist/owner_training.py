# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Synchronize one optimizer across rollout workers and apply Muon independently to each owner."""

import math

import torch
import torch.distributed as dist


class OwnerMuon(torch.optim.Optimizer):
    """Batch the pinned torch.optim.Muon defaults with match_rms_adamw over independent matrices."""

    def __init__(self, parameters, lr):
        super().__init__(parameters, {"lr": lr})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                momentum = state["momentum_buffer"].lerp_(p.grad, 0.05)
                update = p.grad.lerp(momentum, 0.95).bfloat16()
                transpose = p.size(1) > p.size(2)
                if transpose:
                    update = update.mT
                update.div_(update.norm(dim=(1, 2), keepdim=True).clamp_min(1e-7))
                for _ in range(5):
                    gram = update @ update.mT
                    poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
                    update = torch.baddbmm(update, poly, update, beta=3.4445)
                adjusted = lr * 0.2 * math.sqrt(max(p.shape[1:]))
                p.mul_(1 - lr * 0.1).add_(update.mT if transpose else update, alpha=-adjusted)


def owner_optimizers(network):
    matrices = [layer.weight for layer in (network.encoder, network.up, network.down)]
    excluded = {id(p) for p in matrices}
    other = [p for p in network.parameters() if id(p) not in excluded]
    return [OwnerMuon(matrices, lr=3.5e-5), torch.optim.AdamW(other, lr=3.5e-5, fused=True)]


def average_gradients(network):
    """Reduce equal-size local means once per step, before either optimizer updates momentum."""
    params = list(network.parameters())
    flat = torch.cat([p.grad.flatten() for p in params])
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    for param, chunk in zip(params, flat.split([p.numel() for p in params]), strict=True):
        param.grad = chunk.view_as(param)


@torch.no_grad()
def check_replicas(network):
    """Fail if any worker starts or finishes with different weights."""
    flat = torch.nn.utils.parameters_to_vector(network.parameters())
    reference = flat.clone()
    dist.broadcast(reference, src=0)
    torch.testing.assert_close(flat, reference, atol=0, rtol=0)
