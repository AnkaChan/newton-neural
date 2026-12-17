# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise reduced embeddings, tree isolation and the native MJWarp solve with synthetic joint models."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import newton
import torch
import warp as wp

from newton_neural.nedo import (
    NeDOFranka,
    NeDOFreeBody,
    NeDOHinge,
    NeDOReduced,
    NeuralDynamicsOptimizer,
    NeuralReducedOptimizer,
    SolverNeDOReduced,
)
from newton_neural.tests.unittest_utils import add_function_test, get_cuda_test_devices


class TestReduced(unittest.TestCase):
    """The native simulation tests require CUDA. Feature and registration tests also run on CPU."""


class _Slider(NeuralReducedOptimizer):
    def __init__(self):
        super().__init__(["slide"], width=16)

    def forward(self, features):
        return features.new_zeros((len(features), 1, self.width)), -features[..., 0]


def _bind(network, device, xml):
    import mujoco

    wp.init()
    solver = SimpleNamespace(
        mj_model=mujoco.MjModel.from_xml_string("<mujoco><worldbody>" + xml + "</worldbody></mujoco>"),
        device=wp.get_device(str(device)),
        mjw_data=SimpleNamespace(nworld=2),
    )
    network.bind(solver)
    return solver


def test_ownership(test, device):
    test.assertIs(NeuralDynamicsOptimizer.registered("NeDOHinge"), NeDOHinge)
    first = NeDOFreeBody(width=16)
    second = NeDOFreeBody(width=16, share_with=first)
    test.assertIs(first.network, second.network)
    with test.assertRaisesRegex(ValueError, "instances"):
        NeDOReduced([first, first])
    network = NeDOReduced([first, second], history_at_step_start="carry")
    matching = NeDOFreeBody(width=16)
    NeDOReduced([matching, NeDOFreeBody(width=16, share_with=matching)]).load_state_dict(network.state_dict())
    with test.assertRaisesRegex(ValueError, "parameter sharing"):
        NeDOReduced([NeDOFreeBody(width=16), NeDOFreeBody(width=16)]).load_state_dict(network.state_dict())
    with test.assertRaisesRegex(ValueError, "scale scope"):
        NeDOReduced([matching, NeDOFreeBody(width=16, share_with=matching)], scale_by="world").load_state_dict(
            network.state_dict()
        )
    _bind(network, device, '<body><freejoint/><geom size=".1"/></body>' * 2)
    q = torch.zeros((2, 14), device=device)
    q[:, [3, 10]] = 1
    network.initialize(q)
    g = torch.ones((2, 12), device=device)
    with torch.no_grad():
        _, logs = network(g)
        test.assertEqual(logs.shape, (2, 4))
        network.commit(g, logs + 1, torch.tensor([False, True], device=device))
        test.assertEqual(second.history[1].count_nonzero(), 0)
        first.history.zero_()
        test.assertGreater(second.history.count_nonzero(), 0)
        q[0, [10, 13]] = 2**-0.5
        network.initialize(q)
        torch.testing.assert_close(second.history[0, 3:6, 0, 1], torch.tensor([1.0, -1.0, 1.0], device=device))
        network.reset(torch.tensor([True, False, False], device=device))
        test.assertEqual(second.history.count_nonzero(), 0)


def test_trees(test, device):
    xml = '<body><joint type="slide"/><geom size=".1"/></body><body><joint/><geom size=".1"/></body>'
    for scope in ("world", "embodiment"):
        net = NeDOReduced([_Slider(), NeDOHinge(width=16)], scale_by=scope)
        _bind(net, device, xml)
        test.assertEqual(net.scale_groups.tolist(), [0, 1])
        g = torch.tensor([[0.0, 0.0], [2.0, -3.0]], device=device)
        direction, logs = net(g)
        test.assertTrue(torch.isfinite(direction).all())
        test.assertEqual(direction[0, 0], 0)
        test.assertLess(direction[1, 0], 0)
        logs.sum().backward()
        test.assertTrue((net.scales[-1].bias.grad > 0).all())
    with test.assertRaisesRegex(ValueError, "complete moving tree"):
        _bind(NeDOReduced([_Slider(), NeDOHinge(width=16)]), device, xml.replace("</body><body>", ""))
    with test.assertRaisesRegex(ValueError, "native joints"):
        _bind(NeDOReduced([NeDOFranka()]), device, xml)


def test_step(test, device):
    from mujoco_warp._src import solver

    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for i in range(2):
        builder.begin_world()
        builder.add_body(xform=wp.transform(wp.vec3(i, 0.0, 0.045), wp.quat_identity()))
        builder.add_shape_box(i, hx=0.05, hy=0.05, hz=0.05)
        builder.end_world()
    model = builder.finalize(device=str(device))
    state, out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    control = model.control()
    body = NeDOFreeBody(width=16)
    engine = SolverNeDOReduced(
        model, optimizer=NeDOReduced([body]), neural_iterations=1, line_search=True, ls_iterations=50
    )

    def step():
        engine.step(state, out, control, contacts, 0.005)

    with torch.no_grad(), engine._torch_on_warp_stream(), patch.object(solver, "solve", side_effect=AssertionError):
        step()
        cost = engine.last_cost.clone()
        test.assertGreater(engine.mjw_data.nefc.numpy().min(), 0)
        body.network.direction[-1].bias[2] = 1.0
        engine._solve()
        test.assertTrue((engine.last_cost < cost).all())
        test.assertGreater(body.history[..., 1].count_nonzero(), 0)
        body.network.direction[-1].bias.fill_(float("nan"))
        engine._solve()
        test.assertTrue((engine.rejections > 0).all())
        test.assertEqual(body.history.count_nonzero(), 0)
        torch.testing.assert_close(cost, engine.last_cost)
        body.network.direction[-1].bias.zero_()
        body.network.direction[-1].bias[2] = 1.0
        step()
        with wp.ScopedCapture(device=str(device)) as capture:
            step()
        wp.capture_launch(capture.graph)
        test.assertTrue(torch.isfinite(engine.last_cost).all())


add_function_test(TestReduced, "test_ownership", test_ownership)
add_function_test(TestReduced, "test_trees", test_trees)
add_function_test(TestReduced, "test_step", test_step, devices=get_cuda_test_devices())


def test_cross_tree_reaction(test, device):
    """Changing just the left tree's acceleration changes the right tree's reaction through the native rows."""
    builder = newton.ModelBuilder()
    builder.begin_world()
    for x in (-0.045, 0.045):
        body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.05)
    builder.end_world()
    model = builder.finalize(device=str(device))
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    owners = [NeDOFreeBody(width=16), NeDOFreeBody(width=16)]
    engine = SolverNeDOReduced(model, optimizer=NeDOReduced(owners), neural_iterations=1)
    with torch.no_grad(), engine._torch_on_warp_stream():
        test.assertFalse(engine.line_search)
        test.assertNotIsInstance(engine, newton.solvers.SolverMuJoCo)
        owners[0].network.direction[-1].bias[0] = 0.5
        with patch.object(engine, "_search", side_effect=AssertionError):
            engine.step(state, model.state(), model.control(), contacts, 0.005)
        # A direct step accepts even a direction that pushes further into contact.
        expected = torch.full_like(engine._acceleration[:, 0], 0.5).tanh()
        torch.testing.assert_close(owners[0].history[:, 0, 0, 1], expected)
        test.assertEqual(engine.rejections.count_nonzero(), 0)
        test.assertGreater(engine.mjw_data.nefc.numpy().min(), 0)
        reaction = wp.to_torch(engine.mjw_data.qfrc_constraint)
        before = reaction.clone()
        engine._acceleration[:, 0] += 1.0
        engine._objective()
        change = reaction - before
        test.assertGreater(change[:, 6].abs().min(), 0)
        torch.testing.assert_close(change[:, :3], -change[:, 6:9], rtol=1.0e-5, atol=1.0e-5)


add_function_test(TestReduced, "test_cross_tree_reaction", test_cross_tree_reaction, devices=get_cuda_test_devices())
