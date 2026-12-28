"""Run a pelvis-mounted Unitree G1 with two independent wrist loads in MuJoCo."""

import os
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

BASE = np.array([0.164, 0.0, -0.84])
START = 0.644
STROKE = 0.39
WIDTH = 0.327
PINCH = np.array([0.100, -0.0499, 0.026])
# Angles of the three thumb, two middle and two index joints in the left hand.
CLOSED = np.array([-0.65, 0.326, 1.26, -0.34, -0.20, -1.42, -1.72])
MESHES = ("thumb_2", "index_1", "middle_1", "thumb_1", "thumb_0", "index_0", "middle_0", "palm", "wrist")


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
    return wrist.xpos + wrist.xmat.reshape(3, 3) @ (PINCH * [1, 1 - 2 * side, 1]) + BASE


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
            d.qpos[14] = 0.39 - 0.37 * s
            target = [
                START - s * STROKE,
                WIDTH + 0.014 * s + 0.007 * np.sin(np.pi * s),
                0.0040 - 0.045 * s**1.5 - 0.034 * np.sin(np.pi * s),
            ]

            def distance(q, target=target, guess=guess):
                d.qpos[15:22] = q
                mj.mj_kinematics(model, d)
                wrist = d.body(self.ids[0]).xmat.reshape(3, 3)
                return np.r_[
                    tip(d, 0) - target,
                    0.006 * (q - guess),
                    0.009 * (wrist[:, 0] - [1.0, 0.0, 0.0]),
                    0.05 * (wrist[:, 1] - [-0.105, 0.0, 0.995]),
                ]

            guess = least_squares(distance, guess, bounds=model.jnt_range[15:22].T, ftol=1.0e-6).x
            err = np.linalg.norm(distance(guess)[:3])
            if err > 0.004:
                raise ValueError(f"unreachable wrist target {target}, error {err}")
            d.qpos[29:36] = guess * [1, -1, -1, 1, -1, 1, -1]
            d.qpos[22:29] = CLOSED
            d.qpos[36:43] = d.qpos[22:29] * [1, -1, -1, -1, -1, -1, -1]
            self.path.append(d.qpos.copy())
        d.qpos[:] = self.path[0]
        d.ctrl[:] = d.qpos[model.actuator_trnid[:, 0]]
        mj.mj_forward(model, d)

        self.geoms = hand_geoms(model)
        self.links = model.geom_bodyid[self.geoms]
        self.local = Rotation.from_quat(model.geom_quat[self.geoms][:, [1, 2, 3, 0]]).as_matrix()
        d.qpos[[23, 37]] -= np.array([0.133, -0.133])
        mj.mj_forward(model, d)

    def advance(self, s, wrench, close):
        import mujoco as mj

        d = self.data
        idx = min(int(s * 50), 49)
        a, b = self.path[idx : idx + 2]
        target = a + (b - a) * (50 * s - idx)
        target[[23, 37]] += np.array([1.0, -1.0]) * (0.133 * (close - 1.0))
        d.ctrl[:] = target[self.model.actuator_trnid[:, 0]]
        d.qfrc_applied[:] = d.qfrc_bias
        for k, link in enumerate(self.links):
            if np.any(wrench[k]):
                point = d.xpos[link] + d.xmat[link].reshape(3, 3) @ self.model.geom_pos[self.geoms[k]]
                mj.mj_applyFT(self.model, d, wrench[k, 0], wrench[k, 1], point, link, d.qfrc_applied)
        mj.mj_step(self.model, d)
        mj.mj_kinematics(self.model, d)
        return self.poses()

    def poses(self):
        r = self.data.xmat[self.links].reshape(-1, 3, 3)
        p = self.data.xpos[self.links] + np.einsum("ijk,ik->ij", r, self.model.geom_pos[self.geoms]) + BASE
        return np.column_stack((p, Rotation.from_matrix(r @ self.local).as_quat()))


def hand_geoms(model):
    visual = {
        model.mesh(model.geom_dataid[i]).name: i
        for i in np.where(model.geom_group == 2)[0]
        if model.geom_dataid[i] >= 0
    }
    return np.array(
        [
            visual[side + ("_wrist_yaw_link" if part == "wrist" else "_hand_" + part + "_link")]
            for side in ("left", "right")
            for part in MESHES
        ]
    )


def geometry(model, geom):
    j = model.geom_dataid[geom]
    first = model.mesh_vertadr[j]
    start = model.mesh_faceadr[j]
    return model.mesh_vert[first : first + model.mesh_vertnum[j]], model.mesh_face[
        start : start + model.mesh_facenum[j]
    ]
