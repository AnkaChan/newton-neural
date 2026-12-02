"""Validate the preserved physics boundary and the PR optimizer interface."""

import ast
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import newton
import numpy as np
import physics as implementation
import torch
import warp as wp
from legacy.network import Graph, load_neio_checkpoint, replace_rigid_weights
from legacy.rigid import NeIORigid as LegacyOptimizer
from mujoco_warp._src import solver as reference_solver
from physics import SolverNeIOMuJoCo

from newton_neural._src.core import checkpoint as checkpoint_file
from newton_neural._src.neio.network import NeIONetwork as PRNetwork

CHECKPOINT = None
PR_WEIGHTS = Path(__file__).resolve().parents[2] / "newton_neural/_src/neio/weights/neio_rigid.pt"


def contact_model(world_count=2):
    """Two worlds containing a driven mimic pair, active limits, dry friction and ground contact."""
    template = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(template)
    joints = []
    for x in (-0.3, 0.3):
        pose = wp.transform(wp.vec3(x, 0.0, 0.2), wp.quat_identity())
        body = template.add_link(xform=pose)
        template.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        joints.append(
            template.add_joint_prismatic(
                -1,
                body,
                parent_xform=pose,
                axis=newton.Axis.Z,
                limit_lower=-0.01,
                limit_upper=0.01,
                target_ke=120.0,
                target_kd=15.0,
                armature=0.2,
                friction=0.1,
                effort_limit=7.0,
                actuator_mode=newton.JointTargetMode.POSITION,
            )
        )
    template.add_articulation(joints)
    template.set_joint_mimic(joints[1], joints[0])
    template.joint_q[:] = [0.03, 0.025]
    body = template.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.045), wp.quat_identity()))
    template.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    fixed = template.add_body(xform=wp.transform(wp.vec3(0.7, 0.0, 0.2), wp.quat_identity()))
    template.add_shape_box(fixed, hx=0.05, hy=0.05, hz=0.05)
    template.body_flags[fixed] = int(newton.BodyFlags.KINEMATIC)
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.add_ground_plane()
    for world in range(world_count):
        builder.add_world(template, xform=wp.transform(wp.vec3(2.0 * world, 0.0, 0.0), wp.quat_identity()))
    model = builder.finalize(device="cuda:0")
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    return model, state, contacts


@unittest.skipUnless(wp.is_cuda_available(), "The hybrid NeIO study requires CUDA")
class TestNeIOMuJoCo(unittest.TestCase):
    def test_network_weights_only(self):
        """The two-row head maps to the common network without changing its settings or learned function."""
        network = load_neio_checkpoint(str(Path(__file__).parent / "runtime/legacy.pt"), "rigid")
        settings = (network.initial_scale, network.history_window, network.scale_size)
        manifest, state = checkpoint_file.read(PR_WEIGHTS)
        native = PRNetwork(**manifest["settings"])
        native.load_state_dict(state, strict=True)
        replace_rigid_weights(network, str(PR_WEIGHTS))
        self.assertEqual((network.initial_scale, network.history_window, network.scale_size), settings)
        for name, value in network.state_dict().items():
            if not name.startswith("scale_head.2."):
                torch.testing.assert_close(value, state[name], rtol=0, atol=0)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(17)
            group = torch.arange(12) // 4
            graph = Graph(torch.tensor([[0, 1], [1, 2], [4, 5], [8, 9]]), 12, group, torch.ones(12).bool())
            features, scales = torch.randn(12, 42), torch.randn(3, 2)
            args = (features, graph.source, graph.target, graph.inv_degree, group, graph.inv_group_size)
            direction, scale = native(*args, scales)
            mapped_direction, mapped_scale = network(*args, scales.repeat_interleave(3, dim=-1))
            torch.testing.assert_close(mapped_direction, direction, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(mapped_scale, scale.repeat_interleave(3, dim=-1), rtol=1e-5, atol=1e-6)
        network.history_window = 1
        with self.assertRaisesRegex(ValueError, "does not match the shared network"):
            replace_rigid_weights(network, str(PR_WEIGHTS))

    def test_reference_boundary_and_model_changes(self):
        """Keep the numerical reference's actuation, constraints and model updates."""
        model, initial, contacts = contact_model()
        options = {"integrator": "implicitfast", "use_mujoco_contacts": False, "iterations": 100}
        reference = newton.solvers.SolverMuJoCo(model, **options)
        candidate = SolverNeIOMuJoCo(model, checkpoint=CHECKPOINT, oracle=True, **options)
        control = model.control()
        control.joint_target_q.fill_(-0.04)
        for dt in (0.00125, 0.005):
            with self.subTest(dt=dt):
                a, b = model.state(), model.state()
                reference.reset(initial)
                candidate.reset(initial)
                reference.step(initial, a, control, contacts, dt)
                candidate.step(initial, b, control, contacts, dt)
                for field in ("joint_q", "joint_qd", "body_q", "body_qd"):
                    np.testing.assert_allclose(
                        getattr(a, field).numpy(), getattr(b, field).numpy(), atol=2e-5, rtol=2e-5
                    )
                np.testing.assert_allclose(
                    candidate.mjw_data.qfrc_actuator.numpy(), reference.mjw_data.qfrc_actuator.numpy(), atol=1e-6
                )
                self.assertGreater(int(candidate.mjw_data.ne.numpy().min()), 0)
                self.assertGreater(int(candidate.mjw_data.nf.numpy().min()), 0)
                self.assertTrue(np.any(candidate.mjw_data.efc.type.numpy() == 3))  # Joint limit.
                self.assertTrue(np.any(candidate.mjw_data.efc.type.numpy() == 6))  # Pyramidal contact.
            model.joint_target_ke.fill_(90.0)
            reference.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
            candidate.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)

    def test_objective_history_and_no_numerical_fallback(self):
        """Verify the physical objective's derivative, accepted history and uphill rollback."""
        model, initial, contacts = contact_model()
        native = SolverNeIOMuJoCo(
            model,
            checkpoint=CHECKPOINT,
            neural_iterations=0,
            compile=False,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        )
        with torch.no_grad(), native._torch_on_warp_stream():
            with patch.object(reference_solver, "solve", side_effect=AssertionError("Numerical solve in neural mode")):
                native.step(initial, model.state(), model.control(), contacts, 0.005)
            d = native.mjw_data
            initial_cost = native.last_cost.clone()
            acceleration = wp.to_torch(d.qacc).clone()
            # The independently sampled directional derivative must agree with the native force gradient.
            rng = np.random.default_rng(13)
            offset = torch.tensor(rng.normal(size=acceleration.shape), dtype=torch.float32, device="cuda")
            sample = acceleration + 2.0 * offset
            direction = torch.tensor(rng.normal(size=acceleration.shape), dtype=torch.float32, device="cuda")
            direction /= direction.norm(dim=1, keepdim=True)
            wp.copy(d.qacc, wp.from_torch(sample))
            gradient, _ = native._objective()
            expected = (gradient * direction).sum(-1).clone()
            h = 0.02
            wp.copy(d.qacc, wp.from_torch((sample + h * direction).contiguous()))
            _, plus = native._objective()
            plus = plus.clone()
            wp.copy(d.qacc, wp.from_torch((sample - h * direction).contiguous()))
            _, minus = native._objective()
            torch.testing.assert_close((plus - minus) / (2 * h), expected.double(), atol=0.1, rtol=0.002)
            native.neural_iterations = 1
            optimizer = native.rigid_optimizer
            original_iterate, original_commit = optimizer.iterate, optimizer.commit
            proposal = []

            def iterate(data, clear):
                result = original_iterate(data, clear)
                proposal.append(result.clone())
                return result

            def commit(applied):
                indices = native._body_indices
                expected = proposal[-1][indices] * wp.to_torch(native._alpha)[:, None, None]
                torch.testing.assert_close(applied[indices], expected)
                original_commit(applied)

            with (
                patch.object(optimizer, "iterate", side_effect=iterate),
                patch.object(optimizer, "commit", side_effect=commit),
            ):
                native._solve_neural()
            self.assertTrue(torch.all(native.last_cost <= initial_cost + 1e-5))
            self.assertTrue(torch.isfinite(native.last_residual).all())
            self.assertTrue(torch.all(native.last_factor_status == 0))

            # A rejected final candidate must discard the history associated with it.
            # Force an uphill candidate past the line search to exercise rollback itself.
            original_launch = wp.launch

            def uphill(data, clear):
                original_iterate(data, clear)
                return -100.0 * torch.cat((data.body_forces, data.body_torques), -1)

            def launch(kernel, *args, **kwargs):
                if kernel is implementation._line_search:
                    native._alpha.fill_(1.0)
                    return
                return original_launch(kernel, *args, **kwargs)

            with patch.object(optimizer, "iterate", side_effect=uphill), patch.object(wp, "launch", side_effect=launch):
                native._solve_neural()
            self.assertTrue(torch.all(native.last_cost <= initial_cost + 1e-5))
            self.assertEqual(int(torch.count_nonzero(optimizer.last_gradient)), 0)
            self.assertEqual(int(torch.count_nonzero(optimizer.last_update)), 0)
            self.assertEqual(int(torch.count_nonzero(optimizer.older)), 0)

    def test_composition_boundary(self):
        source = Path(implementation.__file__)
        module = ast.parse(source.read_text())
        imports = [n.module for n in ast.walk(module) if isinstance(n, ast.ImportFrom)]
        self.assertFalse(any(name and name.startswith(("experiments.neio", "legacy")) for name in imports))
        self.assertNotIn("newton_neural._src.solvers.solver_neio", imports)
        self.assertNotIn("SolverVBD", source.read_text())
        legacy = source.parent / "legacy"
        self.assertEqual(
            {p.name for p in legacy.glob("*.py")},
            {"__init__.py", "learned.py", "network.py", "rigid.py"},
        )
        for path in legacy.glob("*.py"):
            tree = ast.parse(path.read_text())
            names = {node.name for node in ast.walk(tree) if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
            self.assertTrue(names.isdisjoint({"SolverNeIOMuJoCo", "NeIOStateData", "NeIOOptimizer", "_solve_neural"}))
        replay = ast.parse((source.parent / "replay.py").read_text())
        # Both checkpoint choices must supply the common optimizer; omitting the factory selects the PR pipeline.
        constructors = [
            node
            for node in ast.walk(replay)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "solver_class"
        ]
        self.assertTrue(constructors)
        builders = {node.name for node in ast.walk(replay) if isinstance(node, ast.FunctionDef)}
        for call in constructors:
            factories = [arg.value for arg in call.keywords if arg.arg == "optimizer_factory"]
            self.assertEqual(len(factories), 1)
            self.assertIsInstance(factories[0], ast.Name)
            self.assertIn(factories[0].id, builders)  # Pass the builder directly, never a conditional factory/None.

    def test_compiled_capture_and_selective_reset(self):
        legacy = partial(
            LegacyOptimizer,
            checkpoint=str(Path(__file__).parent / "runtime/legacy.pt"),
            group_by="world",
            history_at_step_start="clear",
            inference="compiled",
        )

        def swapped(solver):
            optimizer = legacy(solver)
            replace_rigid_weights(optimizer.network, str(PR_WEIGHTS))
            return optimizer

        for name, factory in (("native_pr2", None), ("legacy", legacy), ("pr2_weights_shared_optimizer", swapped)):
            with self.subTest(optimizer=name):
                model, initial, contacts = contact_model()
                native = SolverNeIOMuJoCo(
                    model,
                    optimizer_factory=factory,
                    neural_iterations=2,
                    compile=True,
                    integrator="implicitfast",
                    use_mujoco_contacts=False,
                )
                a, b, control = model.state(), model.state(), model.control()
                a.assign(initial)
                with torch.no_grad():
                    native.step(a, b, control, contacts, 0.005)
                    native.step(b, a, control, contacts, 0.005)
                    with wp.ScopedCapture(device=model.device) as capture:
                        native.step(a, b, control, contacts, 0.005)
                        native.step(b, a, control, contacts, 0.005)
                    for _ in range(3):
                        wp.capture_launch(capture.graph)
                    wp.synchronize()
                    self.assertTrue(np.isfinite(a.body_q.numpy()).all())
                    optimizer = native.rigid_optimizer
                    optimizer.last_gradient.fill_(2.0)
                    optimizer.last_update.fill_(3.0)
                    optimizer.older.fill_(4.0)
                    native.reset(a, wp.array([True, False, False], dtype=wp.bool, device=model.device))
                    world = optimizer.node_world
                    for value in (optimizer.last_gradient, optimizer.last_update, optimizer.older):
                        self.assertEqual(int(torch.count_nonzero(value[world == 0])), 0)
                        self.assertTrue(bool(torch.all(value[world == 1] != 0)))


if __name__ == "__main__":
    unittest.main()
