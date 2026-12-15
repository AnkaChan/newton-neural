# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Load the Panda hand for NeDO tabletop contact and rendering from the same MJCF."""

from functools import cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import warp as wp

from newton_neural.examples.nedo_scene import shape_cfg


@cache
def hand():
    """Evaluate the Menagerie model with both sliders at their zero positions."""
    import mujoco  # noqa: PLC0415 - Only needed when loading the hand.

    with ZipFile(Path(__file__).with_name("panda_hand.zip")) as archive:
        assets = {name: archive.read(name) for name in archive.namelist() if name.startswith("assets/")}
        model = mujoco.MjModel.from_xml_string(archive.read("mjx_hand.xml").decode(), assets=assets)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Express both collision and visual geometry in a downward-facing tool frame.
    root = model.body("hand").id
    R = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]]) @ data.xmat[root].reshape(3, 3).T
    pos = (data.geom_xpos - data.xpos[root]) @ R.T
    rot = R @ data.geom_xmat.reshape(-1, 3, 3)
    pad = model.geom("left_finger_pad")
    pos[:, 2] += pad.size[2] - pos[pad.id, 2]
    return model, pos, rot, R @ data.xaxis.T


def add_gripper(builder, mu):
    """Use the Panda's prismatic joints and its primitive collision geometry."""
    import mujoco  # noqa: PLC0415 - Only needed when loading the hand.

    model, pos, rot, axes = hand()
    palm = builder.add_link(is_kinematic=True)
    links = [palm]
    joints = [builder.add_joint_free(palm)]
    for axis, limits in zip(axes.T, model.jnt_range, strict=True):
        finger = builder.add_link()
        links.append(finger)
        joints.append(
            builder.add_joint_prismatic(
                parent=palm, child=finger, axis=wp.vec3(*axis), limit_lower=limits[0], limit_upper=limits[1]
            )
        )
    for i, typ in enumerate(model.geom_type):
        if typ == mujoco.mjtGeom.mjGEOM_MESH:
            continue
        pad = model.geom(i).name.endswith("_pad")
        cfg = shape_cfg(ke=700.0 if pad else 80.0, mu=mu if pad else min(mu, 0.4))
        cfg.margin = 0.00055
        cfg.has_shape_collision = False
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rot[i].ravel())
        xf = wp.transform(wp.vec3(*pos[i]), wp.quat(*np.roll(quat, -1)))
        link = links[model.geom_bodyid[i] - 1]
        a, b, c = model.geom_size[i]
        if pad:
            # Round the pad edges without enlarging the contact surface.
            radius = 0.0035
            cfg.margin += radius
            a, b, c = a - radius, b - radius, c - radius
        if typ == mujoco.mjtGeom.mjGEOM_CAPSULE:
            builder.add_shape_capsule(link, xform=xf, radius=a, half_height=b, cfg=cfg)
        else:
            builder.add_shape_box(link, xform=xf, hx=a, hy=b, hz=c, cfg=cfg)
    builder.add_articulation(joints)
