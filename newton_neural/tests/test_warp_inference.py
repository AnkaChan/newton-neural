# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Warp inference of networks: the layers against PyTorch, the layers it does not have, the
NeIO networks, and ``SolverNeIO`` with the Warp backend."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import warp as wp
from torch import nn

from newton_neural._src.core.warp_inference import SMALL_ROW_COUNT, TUNED_ROW_COUNT
from newton_neural._src.neio.network import Graph, record_warp_inference
from newton_neural.backbones import BackboneMLP
from newton_neural.models import InferenceBackend, Precision, WarpInference
from newton_neural.neio import NeIODeformable, NeIORigid, SolverNeIO
from newton_neural.tests.test_neio import _chain_model, _cloth_model
from newton_neural.tests.unittest_utils import add_function_test, get_cuda_test_devices

ROW_COUNTS = (1, SMALL_ROW_COUNT, SMALL_ROW_COUNT + 1, 33, TUNED_ROW_COUNT + 1)
"""Row counts on both sides of the two switches of the linear layer, with tiles that are not full."""


class TestWarpInference(unittest.TestCase):
    pass


class TestWarpBackendOfNeIO(unittest.TestCase):
    pass


def _ieee(function, *args):
    """Call a PyTorch function without gradients and with IEEE float32 matrix products."""
    found = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad():
            return function(*args)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = found


def _assert_close(test: unittest.TestCase, array: wp.array, expected: torch.Tensor, tolerance: float = 2.0e-5) -> None:
    difference = float((wp.to_torch(array) - expected).abs().max())
    test.assertLess(difference, tolerance * max(1.0, float(expected.abs().max())))


def test_layers_match_torch(test: TestWarpInference, device: torch.device) -> None:
    """A linear layer with each activation and with a skip input, and a layer norm, equal PyTorch to rounding,
    for few rows, many rows, tiles that are not full and widths that are no multiple of a tile."""
    generator = torch.Generator().manual_seed(7)
    for rows in ROW_COUNTS:
        for inputs, outputs in ((9, 96), (96, 384), (384, 96), (42, 192), (192, 768), (768, 192), (200, 7)):
            x = torch.randn(rows, inputs, generator=generator).to(device)
            skip = torch.randn(rows, outputs, generator=generator).to(device)
            layer = nn.Linear(inputs, outputs).to(device)
            norm = nn.LayerNorm(inputs, eps=3.0e-4).to(device)
            with torch.no_grad():
                norm.weight.uniform_(0.5, 1.5)
                norm.bias.uniform_(-0.5, 0.5)
            inference = WarpInference(wp.device_from_torch(device))
            source, skip_array = inference.view(x), inference.view(skip)
            results = [(inference.layer_norm(source, norm), _ieee(norm, x))]
            linear = _ieee(layer, x)
            for activation in (None, nn.SiLU(), nn.GELU(), nn.Tanh()):
                expected = linear if activation is None else _ieee(activation, linear)
                results.append((inference.linear(source, layer, activation), expected))
            results.append(
                (inference.linear(source, layer, nn.SiLU(), skip=skip_array), _ieee(nn.SiLU(), linear + skip))
            )
            inference.run()
            for array, expected in results:
                test.assertEqual(tuple(array.shape), tuple(expected.shape))
                _assert_close(test, array, expected)


def test_sequence_of_a_backbone_matches_torch(test: TestWarpInference, device: torch.device) -> None:
    """The layer sequence of ``BackboneMLP`` runs through ``sequential``: the inference is not bound to NeIO."""
    torch.manual_seed(11)
    backbone = BackboneMLP(width=64, depth=3, window=2).to(device)
    for rows in (4, 300):
        frames = torch.randn(rows, 2 * 64, device=device)
        inference = WarpInference(wp.device_from_torch(device))
        out = inference.sequential(inference.view(frames), backbone.layers)
        inference.run()
        _assert_close(test, out, _ieee(backbone.layers, frames))
    mixed = nn.Sequential(nn.Linear(5, 8), nn.LayerNorm(8), nn.Identity(), nn.Linear(8, 3), nn.Tanh()).to(device)
    frames = torch.randn(6, 5, device=device)
    inference = WarpInference(wp.device_from_torch(device))
    out = inference.sequential(inference.view(frames), mixed)
    inference.run()
    _assert_close(test, out, _ieee(mixed, frames))


def test_segment_mean_matches_torch(test: TestWarpInference, device: torch.device) -> None:
    """Both forms of the segment mean equal an index sum in PyTorch: segments with no row, with one row, with
    fewer rows than the threads of a block and with many more."""
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(1000, 7, generator=generator).to(device)
    count = torch.tensor([0, 1, 5, 31, 32, 33, 700, 0, 198])
    offsets = torch.cat((count.new_zeros(1), count.cumsum(0))).to(torch.int32).to(device)
    items = torch.randint(0, 1000, (int(count.sum()),), generator=generator).to(torch.int32).to(device)
    inv_count = (1.0 / count.clamp_min(1).to(torch.float32))[:, None].to(device).contiguous()
    segment = torch.repeat_interleave(torch.arange(len(count)), count).to(device)
    expected = torch.zeros(len(count), 7, device=device).index_add_(0, segment, x[items.long()]) * inv_count
    for shared in (False, True):
        inference = WarpInference(wp.device_from_torch(device))
        out = inference.segment_mean(
            inference.view(x), inference.view(offsets), inference.view(items), inference.view(inv_count), shared=shared
        )
        inference.run()
        _assert_close(test, out, expected)


def test_parameters_are_read_in_place(test: TestWarpInference, device: torch.device) -> None:
    """A run reads the current weights and inputs. A parameter that trains gets no gradient array from the
    build."""
    layer = nn.Linear(4, 3).to(device)
    test.assertTrue(layer.weight.requires_grad)
    x = torch.randn(5, 4, device=device)
    inference = WarpInference(wp.device_from_torch(device))
    out = inference.linear(inference.view(x), layer)
    test.assertIsNone(layer.weight.grad)
    test.assertIsNone(layer.bias.grad)
    inference.run()
    _assert_close(test, out, _ieee(layer, x))
    with torch.no_grad():
        layer.weight.mul_(-2.0)
        x.add_(1.0)
    inference.run()
    _assert_close(test, out, _ieee(layer, x))


def test_unsupported_layers_raise(test: TestWarpInference, device: torch.device) -> None:
    """A layer or an input that the kernels do not cover raises at build time; nothing is approximated."""
    inference = WarpInference(wp.device_from_torch(device))
    x = inference.empty(4, 6)
    with test.assertRaisesRegex(NotImplementedError, "bias"):
        inference.linear(x, nn.Linear(6, 3, bias=False).to(device))
    with test.assertRaisesRegex(NotImplementedError, "float32"):
        inference.linear(x, nn.Linear(6, 3).to(device).half())
    with test.assertRaisesRegex(ValueError, "width 6"):
        inference.linear(x, nn.Linear(5, 3).to(device))
    with test.assertRaisesRegex(NotImplementedError, "activation"):
        inference.linear(x, nn.Linear(6, 3).to(device), nn.ReLU())
    with test.assertRaisesRegex(NotImplementedError, "activation"):
        inference.linear(x, nn.Linear(6, 3).to(device), nn.GELU(approximate="tanh"))
    with test.assertRaisesRegex(NotImplementedError, "layer norm"):
        inference.layer_norm(x, nn.LayerNorm(6, elementwise_affine=False).to(device))
    with test.assertRaisesRegex(NotImplementedError, "no kernel"):
        inference.sequential(x, nn.Sequential(nn.Linear(6, 3), nn.Dropout()).to(device))
    with test.assertRaisesRegex(ValueError, "contiguous"):
        inference.view(torch.zeros(4, 6, device=device)[:, ::2])
    if device.type == "cuda":
        with test.assertRaisesRegex(ValueError, "is on cpu"):
            inference.view(torch.zeros(4, 6))


def test_neio_networks_match_torch(test: TestWarpBackendOfNeIO, device: torch.device) -> None:
    """The recorded forward pass of both networks of the package equals ``NeIONetwork.forward``."""
    generator = torch.Generator().manual_seed(42)
    for optimizer in (NeIORigid(), NeIODeformable()):
        network = optimizer.network.to(device)
        for nodes in (1, 6, 33, 300):
            groups = min(nodes, 3)
            group = (torch.arange(nodes) % groups).to(device)
            pairs = torch.stack((torch.arange(nodes - 1), torch.arange(1, nodes)), 1).to(device)
            graph = Graph(pairs, nodes, group, torch.ones(nodes, dtype=torch.bool, device=device))
            inputs = torch.randn(nodes, network.input_size, generator=generator).to(device)
            log_scale = torch.tensor(network.initial_log_scale, device=device).expand(groups, -1).clone()
            log_scale += torch.randn(log_scale.shape, generator=generator).to(device)
            expected = _ieee(
                network,
                inputs,
                graph.source,
                graph.target,
                graph.inv_degree,
                graph.group,
                graph.inv_group_size,
                log_scale,
            )
            new_log_scale = torch.zeros_like(log_scale)
            inference, features, direction = record_warp_inference(network, graph, log_scale, new_log_scale)
            features.copy_(inputs)
            inference.run()
            test.assertLess(float((direction - expected[0]).abs().max()), 2.0e-5)
            test.assertLess(float((new_log_scale - expected[1]).abs().max()), 2.0e-5)


def test_backend_option(test: TestWarpBackendOfNeIO, device: torch.device) -> None:
    """``backend="warp"`` resolves to float32 without ``torch.compile``; another precision or ``compile=True``
    raises. The default backend is PyTorch."""
    model = _chain_model(device, 2)
    solver = SolverNeIO(model)
    test.assertIs(solver.backend, InferenceBackend.TORCH)
    test.assertIs(solver.rigid_optimizer.backend, InferenceBackend.TORCH)
    for precision in (None, "fp32", Precision.FP32):
        solver = SolverNeIO(model, backend="warp", precision=precision)
        test.assertEqual(
            (solver.backend, solver.precision, solver.compiled), (InferenceBackend.WARP, Precision.FP32, False)
        )
        test.assertIs(solver.rigid_optimizer.backend, InferenceBackend.WARP)
    test.assertIn("backend='warp'", repr(solver))
    with test.assertRaisesRegex(ValueError, "fp32"):
        SolverNeIO(model, backend="warp", precision="tf32")
    with test.assertRaisesRegex(ValueError, "compile"):
        SolverNeIO(model, backend=InferenceBackend.WARP, compile=True)
    with test.assertRaisesRegex(ValueError, "cuda"):
        SolverNeIO(model, backend="cuda")


def _positions(model, solver: SolverNeIO, steps: int, dt: float) -> np.ndarray:
    s0, s1, control = model.state(), model.state(), model.control()
    for _ in range(steps):
        s0.clear_forces()
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
    return s0.body_q.numpy()[:, :3] if model.body_count else s0.particle_q.numpy()


def test_solver_with_the_warp_backend_follows_torch(test: TestWarpBackendOfNeIO, device: torch.device) -> None:
    """A swinging chain and a hanging cloth move the same with both backends in float32. The first network call
    of each optimizer is checked against the eager PyTorch network by the optimizer itself."""
    for model, moved in ((_chain_model(device, 4), 0.02), (_cloth_model(device, 10, fix_left=True), 0.002)):
        rest = (model.body_q.numpy()[:, :3] if model.body_count else model.particle_q.numpy()).copy()
        torch_run = _positions(model, SolverNeIO(model, precision="fp32", compile=False), 20, 1.0 / 240.0)
        warp_run = _positions(model, SolverNeIO(model, backend="warp"), 20, 1.0 / 240.0)
        test.assertTrue(np.isfinite(warp_run).all())
        test.assertGreater(float(np.abs(torch_run - rest).max()), moved)  # the scene moves
        test.assertLess(float(np.abs(warp_run - torch_run).max()), 1.0e-3)


def test_step_with_the_warp_backend_is_capturable(test: TestWarpBackendOfNeIO, device: torch.device) -> None:
    """A captured step with the Warp backend follows the eager run."""
    dt = 1.0 / 300.0

    def make() -> tuple:
        model = _cloth_model(device, 10, fix_left=True)
        return model, SolverNeIO(model, iterations=5, backend="warp"), model.state(), model.state(), model.control()

    model, solver, s0, s1, control = make()
    for _ in range(2):
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
    torch.cuda.synchronize()
    with wp.ScopedCapture(device=model.device) as capture:
        solver.step(s0, s1, control, None, dt)
        solver.step(s1, s0, control, None, dt)
    for _ in range(9):
        wp.capture_launch(capture.graph)
    replayed = s0.particle_q.numpy()
    _model, solver, s0, s1, control = make()
    for _ in range(20):
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
    test.assertTrue(np.isfinite(replayed).all())
    test.assertLess(float(np.abs(replayed - s0.particle_q.numpy()).max()), 2.0e-3)


for _name, _function in (
    ("test_layers_match_torch", test_layers_match_torch),
    ("test_sequence_of_a_backbone_matches_torch", test_sequence_of_a_backbone_matches_torch),
    ("test_segment_mean_matches_torch", test_segment_mean_matches_torch),
    ("test_parameters_are_read_in_place", test_parameters_are_read_in_place),
    ("test_unsupported_layers_raise", test_unsupported_layers_raise),
):
    add_function_test(TestWarpInference, _name, _function)

for _name, _function in (
    ("test_neio_networks_match_torch", test_neio_networks_match_torch),
    ("test_backend_option", test_backend_option),
    ("test_solver_with_the_warp_backend_follows_torch", test_solver_with_the_warp_backend_follows_torch),
):
    add_function_test(TestWarpBackendOfNeIO, _name, _function)

add_function_test(
    TestWarpBackendOfNeIO,
    "test_step_with_the_warp_backend_is_capturable",
    test_step_with_the_warp_backend_is_capturable,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
