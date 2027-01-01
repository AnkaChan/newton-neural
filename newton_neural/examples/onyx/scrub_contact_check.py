# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test the actual Warp contact kernel independently of the wrist controller."""

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from scrub_lid import DT, seat_contact


def check():
    # Keep the probes high enough to isolate the moving link from the bowl.
    origin = np.array([0.158, 0.0, 0.85])
    local = np.array(
        [
            [-0.190, 0.15, -0.0138],  # seat underside
            [-0.190, 0.0, -0.0138],  # opening
            [-0.083, 0.109, -0.0428],  # foot
            [-0.194, 0.0, 0.0428],  # cover
            [-0.190, 0.15, -0.016],  # clear
        ]
    )
    for angle in (0, 0.61, 1.65):
        rot = Rotation.from_rotvec([0.0, angle, 0.0])
        pose = np.r_[origin, rot.as_quat()]
        body = wp.array(np.stack([pose, pose]).astype("f"), dtype=wp.transform)
        pos = (origin + rot.apply(local)).astype("f")
        old = (pos - DT * rot.apply([0.0, 0.08, 0.0])).astype("f")
        points = wp.array(pos, dtype=wp.vec3)
        prev = wp.array(old, dtype=wp.vec3)
        for gain in (0.0, 1.0):
            reaction = wp.zeros_like(points)
            force = wp.zeros(2, dtype=wp.vec3)
            torque = wp.zeros_like(force)
            pressure = wp.zeros(len(pos), dtype=float)
            wp.launch(
                seat_contact,
                len(pos),
                [points, prev, reaction, body, body, force, torque, pressure, gain],
            )
            f = reaction.numpy()
            np.testing.assert_allclose(pressure.numpy(), gain * np.array([1.08, 0, 1.08, 1.08, 0]), atol=0.001)
            np.testing.assert_allclose(f.sum(0) + force.numpy()[1], 0, atol=1e-6)
            moment = np.cross(pos - origin, f).sum(0)
            np.testing.assert_allclose(moment + torque.numpy()[1], 0, atol=1e-6)
            np.testing.assert_array_equal(f[pressure.numpy() == 0], 0)
            if gain:
                normal = rot.apply([0, 0, 1.0])
                assert f[0] @ normal < 0 and f[2] @ normal < 0 and f[3] @ normal > 0
                assert (f[[0, 2, 3], 1] < 0).all()


if __name__ == "__main__":
    check()
    print("Seat contact checks passed.")
