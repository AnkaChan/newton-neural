"""Test the contact law and a moving triangle against the G1 end links on CPU."""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp
from arm import BASE, Arm
from grip import FingerContact, project, quadrature
from scipy.spatial.transform import Rotation


class FingerTest(unittest.TestCase):
    def force(self, travel, mu, gap=-0.0004):
        return np.array(
            project(
                wp.vec3(0.0),
                wp.vec3(0.0, 0.0, 1.0),
                float(gap),
                wp.vec3(float(travel), 0.0, 0.0),
                0.001,
                0.001,
                float(mu),
                0.0015,
            )
        )

    def test_static(self):
        np.testing.assert_allclose(self.force(0.00005, 1.0), [-0.05, 0, 0.2], atol=1.0e-6)

    def test_sliding_and_zero(self):
        np.testing.assert_allclose(self.force(0.001, 0.5), [-0.1, 0, 0.2], atol=1.0e-6)
        np.testing.assert_allclose(self.force(0.001, 0.0), [0, 0, 0.2], atol=1.0e-6)

    def test_separation(self):
        np.testing.assert_allclose(self.force(0.001, 1.0, 0.0004), 0, atol=1.0e-6)

    def test_area_weights(self):
        for n in (1, 3, 6, 9):
            b = quadrature(n)
            np.testing.assert_allclose(b.sum(1), 1, atol=np.finfo(b.dtype).eps)
            w = np.choose((b == 0.0).sum(1), [1.0, 0.5, 1.0 / 6])
            self.assertAlmostEqual(w.sum(), n * n * 0.5)

    def test_kinematics_and_reactions(self):
        import mujoco as mj

        arm = Arm(1 / 1080)
        arm.data.qpos[:] = arm.path[0]
        mj.mj_forward(arm.model, arm.data)
        pose = arm.poses()
        np.testing.assert_allclose(pose[:, :3], arm.data.geom_xpos[arm.geoms] + BASE, atol=1.0e-8)
        np.testing.assert_allclose(
            Rotation.from_quat(pose[:, 3:]).as_matrix(), arm.data.geom_xmat[arm.geoms].reshape(-1, 3, 3), atol=1.0e-8
        )
        tri = np.array([[0, 1, 2]], dtype=np.int32)
        dt = 1 / 2160
        with wp.ScopedDevice("cpu"):
            solver = FingerContact(arm, tri, dt, 1.0, 0.015)
            q = wp.array([[0.635, 0.315, 0.0038], [0.65, 0.315, 0.0038], [0.65, 0.33, 0.0038]], dtype=wp.vec3)
            state = SimpleNamespace(particle_q=wp.clone(q), particle_qd=wp.zeros_like(q))
            moved = pose.copy()
            moved[:, 0] += 0.0001
            solver.move(moved)
            solver.step(q, state, wp.full(3, 0.000117, dtype=float), 1)
            w = solver.wrench.numpy().reshape(-1, 2, 3)
            self.assertGreater(np.linalg.norm(w), 0.0)
            f = state.particle_qd.numpy() * (0.000117 / dt)
            np.testing.assert_allclose(f.sum(0) + w[:, 0].sum(0), 0, atol=0.0002)
            torque = (
                np.cross(state.particle_q.numpy(), f).sum(0) + np.cross(moved[:, :3], w[:, 0]).sum(0) + w[:, 1].sum(0)
            )
            np.testing.assert_allclose(torque, 0.0, atol=0.0002)


if __name__ == "__main__":
    unittest.main()
