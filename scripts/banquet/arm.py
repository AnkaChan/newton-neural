"""Run a pelvis-mounted Unitree G1 with two independent wrist loads in MuJoCo."""

import os
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

BASE = np.array([0.157, 0.0, -0.84])
START = 0.65
STROKE = 0.39
WIDTH = 0.36
PALM = np.array([0.133, -0.043, 0.0])


def humanoid():
    import mujoco as mj

    path = Path(
        os.getenv("G1_XML")
        or next(Path.home().glob(".cache/newton/mujoco_menagerie_unitree_g1_*/unitree_g1/g1_with_hands.xml"))
    )
    xml = path.read_text().split("<keyframe>")[0] + "</mujoco>"
    xml = xml.replace('<freejoint name="floating_base_joint"/>', "").replace(
        'meshdir="assets"', f'meshdir="{path.resolve().parent}/assets"'
    )
    return mj.MjModel.from_xml_string(xml)


def tip(data, side):
    wrist = data.body(("left", "right")[side] + "_wrist_yaw_link")
    return wrist.xpos + wrist.xmat.reshape(3, 3) @ (PALM * [1, 1 - 2 * side, 1]) + BASE


class Arm:
    def __init__(self, dt):
        import mujoco as mj

        self.model = model = humanoid()
        model.opt.timestep = dt
        self.data = d = mj.MjData(model)
        self.path = []
        guess = [-0.76, 0.5, 0, 0.7, -1.0, 0.2, 0]
        self.ids = [model.body(s + "_wrist_yaw_link").id for s in ("left", "right")]
        for s in np.linspace(0, 1, 51):
            d.qpos[14] = 0.36 - 0.34 * s
            target = [START - s * STROKE, WIDTH + 0.065 * s, 0.001 - 0.045 * s**1.5]

            def distance(q, target=target, guess=guess):
                d.qpos[15:22] = q
                mj.mj_kinematics(model, d)
                wrist = d.body(self.ids[0]).xmat.reshape(3, 3)
                return np.r_[
                    tip(d, 0) - target,
                    0.006 * (q - guess),
                    0.015 * (wrist[:, 0] - [0.92, 0.0, -0.38]),
                    0.018 * (wrist[:, 1] - [0.0, 0.0, 1.0]),
                ]

            guess = least_squares(distance, guess, bounds=model.jnt_range[15:22].T, ftol=1.0e-6).x
            err = np.linalg.norm(distance(guess)[:3])
            if err > 0.004:
                raise ValueError(f"unreachable wrist target {target}, error {err}")
            d.qpos[29:36] = guess * [1, -1, -1, 1, -1, 1, -1]
            d.qpos[22:29] = [0.0, 0.65, 1.0, -0.9, -1.2, -0.9, -1.2]
            d.qpos[36:43] = d.qpos[22:29] * [1, -1, -1, -1, -1, -1, -1]
            self.path.append(d.qpos.copy())
        d.qpos[:] = self.path[0]
        d.ctrl[:] = d.qpos[model.actuator_trnid[:, 0]]
        mj.mj_forward(model, d)

    def advance(self, s, force):
        import mujoco as mj

        d = self.data
        idx = min(int(s * 50), 49)
        a, b = self.path[idx : idx + 2]
        d.ctrl[:] = (a + (b - a) * (50 * s - idx))[self.model.actuator_trnid[:, 0]]
        d.qfrc_applied[:] = d.qfrc_bias
        for side, body in enumerate(self.ids):
            mj.mj_applyFT(self.model, d, force[side], np.zeros(3), tip(d, side) - BASE, body, d.qfrc_applied)
        mj.mj_step(self.model, d)
        return self.hands()

    def hands(self):
        return np.array([tip(self.data, side) for side in range(2)])
