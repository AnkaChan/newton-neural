# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``NeIONetwork``: the trained network of both NeIO optimizers, with its node graph and its input features.

One module serves NeIO rigid (6 + 12 ``history_window`` inputs, width 192, 6 outputs, two step scales: translation
and rotation) and NeIO deformable (9 inputs, width 96, 3 outputs, one step scale). Its parameter names are the keys
of the training files, so the weights of a training load unchanged.
All group operations are index based (scatter and gather), so the nodes of a normalisation group need not be
contiguous.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import warp as wp
from torch import nn

from ..core.warp_inference import WarpInference

Tensor = torch.Tensor

SOFT_CLIP = 10.0


def soft_clip(value: Tensor) -> Tensor:
    """``10 tanh(x / 10)`` per coordinate: the smooth limit on every network input."""
    return SOFT_CLIP * torch.tanh(value / SOFT_CLIP)


def history_features(
    gradient: Tensor, last_gradient: Tensor, last_update: Tensor, older: Tensor | None, rms: Tensor
) -> Tensor:
    """Node inputs of NeIO rigid: the gradient, then the (gradient, direction) pairs of the last ``history_window``
    iterations, newest first. Every gradient is divided by the RMS of the current gradient ``rms`` [N, V]; a stored
    direction is the output of the direction head and has no unit, so nothing divides it. Every channel is
    soft-clipped.

    ``older`` [N, 2 V (history_window - 1)] holds the pairs before the last pair, newest first; None for window 1.
    """
    vector = gradient.shape[-1]
    channels = [soft_clip(gradient / rms), soft_clip(last_gradient / rms), soft_clip(last_update)]
    if older is not None:
        for start in range(0, older.shape[-1], 2 * vector):
            channels.append(soft_clip(older[:, start : start + vector] / rms))
            channels.append(soft_clip(older[:, start + vector : start + 2 * vector]))
    return torch.cat(channels, -1)


def group_sum(value: Tensor, group: Tensor, group_count: int) -> Tensor:
    """Sum of the rows of ``value`` [N, ...] per group -> [G, ...]; one scatter-add."""
    out = torch.zeros((group_count, *value.shape[1:]), dtype=value.dtype, device=value.device)
    return out.index_add_(0, group, value)


def group_amax(value: Tensor, group: Tensor, group_count: int) -> Tensor:
    """Maximum of ``value`` [N] (>= 0) per group -> [G]; an empty group gives 0."""
    out = torch.zeros(group_count, dtype=value.dtype, device=value.device)
    return out.scatter_reduce_(0, group, value, "amax", include_self=True)


def group_rms(gradient: Tensor, free_count: Tensor, group: Tensor) -> Tensor:
    """RMS of ``gradient`` [N, V] over the free coordinates of each group -> [G].

    ``gradient`` is zero on the kinematic rows; ``free_count`` [G] is the number of free nodes per group. The peak
    scaling keeps the squares in range for float32, as the feature code of the training does.
    """
    group_count = int(free_count.shape[0])
    tiny = torch.finfo(gradient.dtype).tiny
    peak = group_amax(gradient.abs().amax(-1), group, group_count)
    scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))[group, None]
    count = (free_count.to(gradient.dtype) * gradient.shape[-1]).clamp_min(1)
    mean_square = group_sum(scaled.square().sum(-1), group, group_count) / count
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


class Graph:
    """Directed edges of a node graph (both directions of every pair plus self loops), the inverse in-degree and
    the normalisation groups. Built once per model by ``bind``; plain tensors, no parameters."""

    def __init__(self, pairs: Tensor, node_count: int, group: Tensor, free: Tensor):
        """``pairs`` [M, 2] undirected node pairs; ``group`` [N] group of each node; ``free`` [N] bool."""
        device = group.device
        pairs = pairs.to(device=device, dtype=torch.long).reshape(-1, 2)
        loops = torch.arange(node_count, device=device)
        source = torch.cat((pairs[:, 0], pairs[:, 1], loops))
        target = torch.cat((pairs[:, 1], pairs[:, 0], loops))
        order = torch.argsort(target, stable=True)  # CSR by target, as the graph of the training
        self.source = source[order].contiguous()
        self.target = target[order].contiguous()
        degree = torch.bincount(self.target, minlength=node_count)
        self.row_ptr = torch.cat((degree.new_zeros(1), degree.cumsum(0))).contiguous()
        self.inv_degree = (1.0 / degree.clamp_min(1).to(torch.float32))[:, None]
        self.node_count = int(node_count)
        self.group = group.to(torch.long).contiguous()
        self.group_count = int(self.group.max()) + 1 if node_count else 0
        self.free = free.to(torch.bool)
        self.free_count = group_sum(self.free.to(torch.float32), self.group, self.group_count)
        nodes = torch.bincount(self.group, minlength=self.group_count).clamp_min(1)
        self.inv_group_size = (1.0 / nodes.to(torch.float32))[:, None]

    def neighbour_mean(self, value: Tensor) -> Tensor:
        """Mean of ``value`` [N, W] over the in-neighbours of each node (self loop included)."""
        out = torch.zeros_like(value).index_add_(0, self.target, value[self.source])
        return out * self.inv_degree.to(value.dtype)

    def group_mean(self, value: Tensor) -> Tensor:
        """Mean of ``value`` [N, W] over all nodes of each group -> [G, W]."""
        return group_sum(value, self.group, self.group_count) * self.inv_group_size.to(value.dtype)


class _MeanBlock(nn.Module):
    """``x += projection(mean of norm1(x) over the neighbours)``; ``x += mlp(norm2(x))``."""

    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))


class NeIONetwork(nn.Module):
    """Encoder, ``depth`` neighbour-mean blocks, output norm, a direction head and a step-scale head.

    Args:
        input_size: Numbers per node (9 deformable; rigid: 6 + 12 ``history_window``, so 18 for window 1).
        width: Hidden width.
        vector_size: Outputs of the direction head per node (3 or 6).
        scale_size: Outputs of the scale head per group: 1 (one step scale, NeIO deformable) or 2 (one for the
            translation and one for the rotation of a body, NeIO rigid).
        depth: Number of blocks.
        initial_scale: Start step scale [m]; with two step scales, that of the translation.
        history_window: Number of earlier iterations whose gradient and update the network reads.
        initial_rotational_scale: NeIO rigid only: start step scale of the rotation [rad]. ``None`` for a network
            with one step scale.
        scale_carry_ratio: NeIO rigid only; the optimizer applies it. At the start of a time step a step scale
            that the last step left outside ``[initial / ratio, initial * ratio]`` moves to the nearer bound.
            ``None`` for a network with one step scale.
    """

    def __init__(
        self,
        input_size: int,
        width: int,
        vector_size: int,
        scale_size: int,
        depth: int = 1,
        initial_scale: float = 1.0e-4,
        history_window: int = 1,
        initial_rotational_scale: float | None = None,
        scale_carry_ratio: float | None = None,
    ):
        super().__init__()
        if (scale_size == 2) != (initial_rotational_scale is not None) or (scale_size == 2) != (
            scale_carry_ratio is not None
        ):
            raise ValueError("a network with two step scales, and no other, has a rotational scale and a carry ratio")
        self.history_window = history_window
        self.initial_rotational_scale = None if initial_rotational_scale is None else float(initial_rotational_scale)
        self.scale_carry_ratio = None if scale_carry_ratio is None else float(scale_carry_ratio)
        self.input_size, self.width, self.vector_size, self.scale_size = input_size, width, vector_size, scale_size
        self.depth = depth
        self.initial_scale = float(initial_scale)
        self.input_encoder = nn.Sequential(nn.Linear(input_size, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(_MeanBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, vector_size))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, scale_size))

    @property
    def initial_log_scale(self) -> list[float]:
        """Logarithm of each start step scale, ``scale_size`` values."""
        if self.initial_rotational_scale is None:
            return [math.log(self.initial_scale)]
        return [math.log(self.initial_scale), math.log(self.initial_rotational_scale)]

    def settings(self) -> dict[str, Any]:
        """The constructor arguments as plain data; a checkpoint stores them and ``NeIONetwork(**settings)``
        rebuilds the network."""
        return {
            "input_size": self.input_size,
            "width": self.width,
            "vector_size": self.vector_size,
            "scale_size": self.scale_size,
            "depth": self.depth,
            "initial_scale": self.initial_scale,
            "history_window": self.history_window,
            "initial_rotational_scale": self.initial_rotational_scale,
            "scale_carry_ratio": self.scale_carry_ratio,
        }

    def trunk(self, features: Tensor, source: Tensor, target: Tensor, inv_degree: Tensor) -> Tensor:
        """Hidden state of each node [N, width] after the encoder, the blocks and the output norm."""
        # The residual stream is float32 in every precision: under the 16-bit precisions only the linear layers
        # compute in 16 bits, and ``float()`` returns a float32 tensor as it is.
        hidden = self.input_encoder(features).float()
        for block in self.blocks:
            mean = torch.zeros_like(hidden).index_add_(0, target, block.norm1(hidden)[source]) * inv_degree
            hidden = hidden + block.projection(mean).float()
            hidden = hidden + block.mlp(block.norm2(hidden)).float()
        return self.output_norm(hidden)

    def forward(
        self,
        features: Tensor,
        source: Tensor,
        target: Tensor,
        inv_degree: Tensor,
        group: Tensor,
        inv_group_size: Tensor,
        log_scale: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """(direction [N, V] in (-1, 1), new log step scale [G, S]) from the node inputs and the old log scale."""
        hidden = self.trunk(features, source, target, inv_degree)
        direction = torch.tanh(self.direction_head(hidden).float())
        pooled = torch.zeros((log_scale.shape[0], hidden.shape[1]), dtype=hidden.dtype, device=hidden.device)
        pooled = pooled.index_add_(0, group, hidden) * inv_group_size
        controller = 2.0 * torch.tanh(self.scale_head(pooled).float() / 2.0) - 1.0
        return direction, log_scale + controller.to(log_scale.dtype)


@wp.kernel(enable_backward=False)
def add_scale_controller(head: wp.array2d[float], log_scale: wp.array2d[float], new_log_scale: wp.array2d[float]):
    """``new_log_scale = log_scale + 2 tanh(head / 2) - 1``; one thread per step scale."""
    i, j = wp.tid()
    new_log_scale[i, j] = log_scale[i, j] + (2.0 * wp.tanh(head[i, j] * 0.5) - 1.0)


def record_warp_inference(
    network: NeIONetwork, graph: Graph, log_scale: Tensor, new_log_scale: Tensor
) -> tuple[WarpInference, Tensor, Tensor]:
    """Record :meth:`NeIONetwork.forward` on ``graph`` as Warp launches.

    A run of the returned evaluation reads ``features`` and ``log_scale`` and writes ``direction`` and
    ``new_log_scale``. The four tensors and the parameters of ``network`` are read and written in place.

    Args:
        network: The network, in float32 on the device of ``graph``.
        graph: Node graph and groups of the model.
        log_scale: Logarithm of the step scales of the groups, shape [G, S]; an input of every run.
        new_log_scale: Output of every run, shape [G, S].

    Returns:
        The evaluation, its input ``features`` [N, input_size] and its output ``direction`` [N, V] in (-1, 1).
    """
    device = graph.group.device
    inference = WarpInference(wp.device_from_torch(device))
    features = torch.zeros(graph.node_count, network.input_size, dtype=torch.float32, device=device)
    row_ptr = inference.view(graph.row_ptr.to(torch.int32))
    source = inference.view(graph.source.to(torch.int32))
    inv_degree = inference.view(graph.inv_degree)

    hidden = inference.sequential(inference.view(features), network.input_encoder)
    for block in network.blocks:
        mean = inference.segment_mean(inference.layer_norm(hidden, block.norm1), row_ptr, source, inv_degree)
        hidden = inference.linear(mean, block.projection, skip=hidden)
        wide = inference.linear(inference.layer_norm(hidden, block.norm2), block.mlp[0], block.mlp[1])
        hidden = inference.linear(wide, block.mlp[2], skip=hidden)
    hidden = inference.layer_norm(hidden, network.output_norm)
    direction = inference.linear(
        inference.linear(hidden, network.direction_head[0], network.direction_head[1]),
        network.direction_head[2],
        nn.Tanh(),
    )
    # the nodes of each group, one group after the other: the segments of the pooled mean
    order = torch.argsort(graph.group, stable=True)
    count = torch.bincount(graph.group, minlength=graph.group_count)
    offsets = torch.cat((count.new_zeros(1), count.cumsum(0)))
    pooled = inference.segment_mean(
        hidden,
        inference.view(offsets.to(torch.int32)),
        inference.view(order.to(torch.int32)),
        inference.view(graph.inv_group_size),
        shared=True,
    )
    head = inference.sequential(pooled, network.scale_head)
    inference.launch(add_scale_controller, head.shape, [head, inference.view(log_scale), inference.view(new_log_scale)])
    return inference, features, wp.to_torch(direction)
