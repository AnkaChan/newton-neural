# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Float32 network inference with Warp kernels (:class:`WarpInference`).

A PyTorch module of linear layers, layer norms and activations is turned once into a fixed list of recorded Warp
launches. A run replays the list: no PyTorch operator runs, and the launches are the same in every run, so the
caller can record them into a CUDA graph. The parameters are read in place from the PyTorch module.
"""

from __future__ import annotations

import functools
from enum import StrEnum
from typing import Any

import warp as wp
from torch import Tensor, nn

wp.set_module_options({"enable_backward": False})

SMALL_ROW_COUNT = 16
"""Up to this number of rows a linear layer runs one block of threads per output value; above it, it runs tiled
matrix products."""

LANE_COUNT = 32
"""Threads that share one dot product or one segment sum on CUDA (one warp). The CPU runs one thread."""

MATRIX_BLOCK_DIM = 128
"""Threads per block of a tiled matrix product on CUDA."""

DEFAULT_TILES = (16, 32, 384)
"""Rows, output columns and input columns of one tile of a tiled matrix product."""

TUNED_TILES = {
    (96, 96): (32, 32, 96),
    (96, 384): (32, 64, 96),
    (384, 96): (32, 32, 192),
}
"""Tiles measured faster than :data:`DEFAULT_TILES` on an L40 for at least :data:`TUNED_ROW_COUNT` rows, by the
input and output width of the layer. The widths are those of the NeIO deformable network."""

TUNED_ROW_COUNT = 256
"""Number of rows from which :data:`TUNED_TILES` apply."""


class InferenceBackend(StrEnum):
    """Library that evaluates a deployed network."""

    TORCH = "torch"
    """PyTorch, under the precision and compile options of the deployment. Default."""

    WARP = "warp"
    """Warp kernels in IEEE float32 (:class:`WarpInference`)."""


@wp.func
def _silu(x: float):
    return x / (1.0 + wp.exp(-x))


@wp.func
def _gelu(x: float):
    return x * (0.5 * (1.0 + wp.erf(x * 0.7071067811865475)))


@functools.cache
def _linear_kernel(
    input_size: int, activation: str, residual: bool, small: bool, tile_m: int, tile_n: int, tile_k: int
) -> wp.Kernel:
    """``out = activation(x weights^T + bias [+ skip])`` for one layer shape; a kernel of its own per shape.

    ``small``: one block per output value; its threads share the dot product. Else: one block per tile of
    ``tile_m`` rows and ``tile_n`` output columns, and the input columns in chunks of ``tile_k``. A tile that
    reaches past the array reads zeros and stores nothing there.
    """
    chunk = min(input_size, tile_k)

    @wp.kernel(module="unique", enable_backward=False)
    def linear(
        x: wp.array2d[float],
        weights: wp.array2d[float],
        bias: wp.array[float],
        skip: wp.array2d[float],
        out: wp.array2d[float],
    ):
        i, j, lane = wp.tid()
        if wp.static(small):
            a = wp.tile_load(x[i], shape=wp.static(input_size))
            b = wp.tile_load(weights[j], shape=wp.static(input_size))
            value = wp.tile_sum(wp.tile_map(wp.mul, a, b))[0] + bias[j]
            if wp.static(residual):
                value += skip[i, j]
            if wp.static(activation == "silu"):
                value = _silu(value)
            elif wp.static(activation == "gelu"):
                value = _gelu(value)
            elif wp.static(activation == "tanh"):
                value = wp.tanh(value)
            if lane == 0:
                out[i, j] = value
        else:
            acc = wp.tile_zeros(shape=(tile_m, tile_n), dtype=float)
            # a runtime loop over the input chunks reuses shared memory; unrolling a wide layer would not fit
            for k in range((x.shape[1] + tile_k - 1) // tile_k):
                a = wp.tile_load(x, shape=(tile_m, wp.static(chunk)), offset=(i * tile_m, k * tile_k))
                b = wp.tile_load(weights, shape=(tile_n, wp.static(chunk)), offset=(j * tile_n, k * tile_k))
                wp.tile_matmul(a, wp.tile_transpose(b), acc)
            bias_tile = wp.tile_load(bias, shape=tile_n, offset=j * tile_n)
            values = acc + wp.tile_broadcast(wp.tile_reshape(bias_tile, shape=(1, tile_n)), shape=(tile_m, tile_n))
            if wp.static(residual):
                values += wp.tile_load(skip, shape=(tile_m, tile_n), offset=(i * tile_m, j * tile_n))
            if wp.static(activation == "silu"):
                values = wp.tile_map(_silu, values)
            elif wp.static(activation == "gelu"):
                values = wp.tile_map(_gelu, values)
            elif wp.static(activation == "tanh"):
                values = wp.tile_map(wp.tanh, values)
            wp.tile_store(out, values, offset=(i * tile_m, j * tile_n))

    return linear


@functools.cache
def _layer_norm_kernel(width: int) -> wp.Kernel:
    """Layer norm over the columns of each row, for one width; one block per row."""

    @wp.kernel(module="unique", enable_backward=False)
    def layer_norm(
        x: wp.array2d[float], weight: wp.array[float], bias: wp.array[float], epsilon: float, out: wp.array2d[float]
    ):
        i, _lane = wp.tid()
        values = wp.tile_load(x[i], shape=wp.static(width))
        centered = wp.tile_map(wp.sub, values, wp.tile_sum(values)[0] / float(wp.static(width)))
        variance = wp.tile_sum(wp.tile_map(wp.mul, centered, centered))[0] / float(wp.static(width))
        scaled = centered * (1.0 / wp.sqrt(variance + epsilon))
        affine = wp.tile_map(wp.mul, scaled, wp.tile_load(weight, shape=wp.static(width)))
        wp.tile_store(out[i], affine + wp.tile_load(bias, shape=wp.static(width)))

    return layer_norm


@wp.kernel
def _segment_mean(
    x: wp.array2d[float],
    offsets: wp.array[int],
    items: wp.array[int],
    inv_count: wp.array2d[float],
    out: wp.array2d[float],
):
    """Mean of the rows ``items[offsets[i]:offsets[i + 1]]`` of ``x``; one thread per output value."""
    i, j = wp.tid()
    value = float(0.0)
    for k in range(offsets[i], offsets[i + 1]):
        value += x[items[k], j]
    out[i, j] = value * inv_count[i, 0]


@wp.kernel
def _segment_mean_shared(
    x: wp.array2d[float],
    offsets: wp.array[int],
    items: wp.array[int],
    inv_count: wp.array2d[float],
    lane_count: int,
    out: wp.array2d[float],
):
    """The same mean for long segments; one block per output value, whose ``lane_count`` threads share the sum."""
    i, j, lane = wp.tid()
    value = float(0.0)
    for k in range(offsets[i] + lane, offsets[i + 1], lane_count):
        value += x[items[k], j]
    total = wp.tile_sum(wp.tile(value))[0]
    if lane == 0:
        out[i, j] = total * inv_count[i, 0]


_ACTIVATIONS = {nn.SiLU: "silu", nn.GELU: "gelu", nn.Tanh: "tanh"}


def _activation_name(module: nn.Module) -> str:
    """Name of ``module`` in the linear kernel; raises for an activation that the kernel does not have."""
    name = _ACTIVATIONS.get(type(module))
    if name is None or (isinstance(module, nn.GELU) and module.approximate != "none"):
        raise NotImplementedError(f"WarpInference has no kernel for the activation {module!r}")
    return name


class WarpInference:
    """A float32 network evaluation as a fixed list of recorded Warp launches.

    Build the list once with the layer methods, in the order of the network: each takes an input array and
    returns the array that its launch writes. :meth:`run` replays the list. All shapes are fixed at build time.
    The weights are read in place from the PyTorch layers, so a weight update is seen by the next run, and a
    layer that is moved or cast after the build must be built again.

    The arithmetic is IEEE float32 on every device; sums run in another order than in PyTorch, so results agree
    to rounding and not bit for bit. On CUDA a linear layer with more than :data:`SMALL_ROW_COUNT` rows uses
    tiled matrix products.

    Args:
        device: Warp device of every array of the evaluation.
    """

    def __init__(self, device: wp.Device | str) -> None:
        self.device = wp.get_device(device)
        self._commands: list[Any] = []
        # Parameter views, index arrays and layer outputs. A recorded launch holds raw pointers, so the owners
        # live here for the lifetime of the evaluation.
        self._owners: list[Any] = []
        self._lane_count = LANE_COUNT if self.device.is_cuda else 1

    def __repr__(self) -> str:
        return f"{type(self).__name__}(device={str(self.device)!r}, launches={len(self._commands)})"

    def empty(self, rows: int, width: int) -> wp.array2d[float]:
        """Allocate an array ``[rows, width]`` that lives as long as the evaluation: an input or a layer output."""
        value = wp.empty((rows, width), dtype=float, device=self.device)
        self._owners.append(value)
        return value

    def view(self, tensor: Tensor) -> wp.array:
        """Wrap ``tensor`` as a Warp array without a copy. The tensor must be contiguous and on the device."""
        if not tensor.is_contiguous():
            raise ValueError("WarpInference reads a tensor in place, so the tensor must be contiguous")
        if wp.device_from_torch(tensor.device) != self.device:
            raise ValueError(f"the tensor is on {tensor.device}, and the evaluation is on {self.device}")
        value = wp.from_torch(tensor, requires_grad=False)  # no gradient array for a parameter that trains
        self._owners.append((tensor, value))
        return value

    def launch(self, kernel: wp.Kernel, dim: Any, inputs: list[Any], *, block_dim: int | None = None) -> None:
        """Record one launch of ``kernel``. With ``block_dim`` the launch is tiled: the kernel gets one more
        trailing thread index, with ``block_dim`` values on CUDA and one value on the CPU."""
        if block_dim is None:
            command = wp.launch(kernel, dim=dim, inputs=inputs, device=self.device, record_cmd=True)
        else:
            command = wp.launch_tiled(
                kernel, dim=dim, inputs=inputs, device=self.device, block_dim=block_dim, record_cmd=True
            )
        self._commands.append(command)

    def linear(
        self,
        x: wp.array2d[float],
        layer: nn.Linear,
        activation: nn.Module | None = None,
        *,
        skip: wp.array2d[float] | None = None,
    ) -> wp.array2d[float]:
        """Record ``activation(layer(x) + skip)`` and return its output ``[rows, layer.out_features]``.

        Args:
            x: Input ``[rows, layer.in_features]``.
            layer: Linear layer with a bias and float32 parameters.
            activation: ``nn.SiLU``, ``nn.GELU`` (exact form), ``nn.Tanh`` or ``None``.
            skip: Array ``[rows, layer.out_features]`` added before the activation, for a residual connection.
        """
        if layer.bias is None or layer.weight.dtype.itemsize != 4 or not layer.weight.dtype.is_floating_point:
            raise NotImplementedError("WarpInference needs a linear layer with a bias and float32 parameters")
        if x.shape[1] != layer.in_features:
            raise ValueError(f"the layer takes {layer.in_features} inputs, got an array of width {x.shape[1]}")
        name = "" if activation is None else _activation_name(activation)
        rows = x.shape[0]
        small = rows <= SMALL_ROW_COUNT
        tiles = DEFAULT_TILES
        if rows >= TUNED_ROW_COUNT:
            tiles = TUNED_TILES.get((layer.in_features, layer.out_features), DEFAULT_TILES)
        out = self.empty(rows, layer.out_features)
        kernel = _linear_kernel(layer.in_features, name, skip is not None, small, *tiles)
        inputs = [x, self.view(layer.weight), self.view(layer.bias), x if skip is None else skip, out]
        if small:
            self.launch(kernel, out.shape, inputs, block_dim=LANE_COUNT)
        else:
            tile_m, tile_n, _ = tiles
            dim = ((rows + tile_m - 1) // tile_m, (layer.out_features + tile_n - 1) // tile_n)
            self.launch(kernel, dim, inputs, block_dim=MATRIX_BLOCK_DIM)
        return out

    def layer_norm(self, x: wp.array2d[float], layer: nn.LayerNorm) -> wp.array2d[float]:
        """Record ``layer(x)`` for a layer norm over the columns, with weight and bias, and return its output."""
        if tuple(layer.normalized_shape) != (x.shape[1],) or layer.weight is None or layer.bias is None:
            raise NotImplementedError(
                "WarpInference needs a layer norm over the last dimension, with a weight and a bias"
            )
        out = self.empty(*x.shape)
        inputs = [x, self.view(layer.weight), self.view(layer.bias), float(layer.eps), out]
        self.launch(_layer_norm_kernel(x.shape[1]), x.shape[0], inputs, block_dim=2 * LANE_COUNT)
        return out

    def sequential(self, x: wp.array2d[float], layers: nn.Sequential) -> wp.array2d[float]:
        """Record a sequence of linear layers, each with or without an activation after it, and layer norms."""
        modules = list(layers)
        index = 0
        while index < len(modules):
            module = modules[index]
            if isinstance(module, nn.Linear):
                following = modules[index + 1] if index + 1 < len(modules) else None
                if following is not None and type(following) in _ACTIVATIONS:
                    x = self.linear(x, module, following)
                    index += 1
                else:
                    x = self.linear(x, module)
            elif isinstance(module, nn.LayerNorm):
                x = self.layer_norm(x, module)
            elif not isinstance(module, nn.Identity):
                raise NotImplementedError(f"WarpInference has no kernel for {module!r} at this place of a sequence")
            index += 1
        return x

    def segment_mean(
        self,
        x: wp.array2d[float],
        offsets: wp.array[int],
        items: wp.array[int],
        inv_count: wp.array2d[float],
        *,
        shared: bool = False,
    ) -> wp.array2d[float]:
        """Record the mean of row sets of ``x`` and return its output ``[segment_count, width]``.

        Segment ``i`` is the rows ``items[offsets[i]:offsets[i + 1]]``; its sum is multiplied by
        ``inv_count[i, 0]``. This is the mean over the neighbours of a node and the mean over a group of nodes.

        Args:
            x: Input ``[rows, width]``.
            offsets: Start of each segment in ``items``, and the end of the last, ``[segment_count + 1]``.
            items: Row indices of all segments, one segment after the other.
            inv_count: One over the number of rows of each segment, ``[segment_count, 1]``.
            shared: True for long segments: the threads of a block share the sum of one output value.
        """
        out = self.empty(offsets.shape[0] - 1, x.shape[1])
        if shared:
            inputs = [x, offsets, items, inv_count, self._lane_count, out]
            self.launch(_segment_mean_shared, out.shape, inputs, block_dim=LANE_COUNT)
        else:
            self.launch(_segment_mean, out.shape, [x, offsets, items, inv_count, out])
        return out

    def run(self) -> None:
        """Replay every recorded launch, in the order of the build."""
        for command in self._commands:
            command.launch()
