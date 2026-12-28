# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Build maximal Newton states from HARP bodies, keeping the authored filters and active convex pieces."""

from functools import lru_cache

import newton
import numpy as np
import warp as wp
from harp.scene_io import restore_model
from leco._src.rigid.assets import Source
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def rot(q):
    return Rotation.from_quat(np.roll(q, -1))


def transform(pos, q=(1.0, 0.0, 0.0, 0.0)):
    return wp.transform(wp.vec3(*pos), wp.quat(*np.roll(q, -1)))


@lru_cache(maxsize=600)
def hull(data):
    vertices = np.frombuffer(data, dtype=np.float32).reshape(-1, 3)
    poly = ConvexHull(vertices)
    faces = poly.simplices.copy()
    a, b, c = vertices[faces].transpose(1, 0, 2)
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), poly.equations[:, :3]) < 0
    faces[flip] = faces[flip][:, ::-1]
    ids, index = np.unique(faces, return_inverse=True)
    return newton.Mesh(vertices[ids], index.reshape(-1), compute_inertia=False, maxhullvert=len(ids))


def excluded(m, geom):
    # MuJoCo collision bits and welded parent suppression. No explicit pair list in these demos.
    assert m.npair == 0 and m.opt.disableflags == 0
    ids = m.geom_bodyid[geom]
    weld = m.body_weldid[ids]
    parent = m.body_weldid[m.body_parentid[weld]]
    mask = m.geom_contype[geom, None] & m.geom_conaffinity[None, geom]
    related = (parent[:, None] == weld[None, :]) & (weld[None, :] != 0)
    signature = (np.minimum(ids[:, None], ids[None, :]) << 16) + np.maximum(ids[:, None], ids[None, :])
    block = (
        ((mask | mask.T) == 0)
        | (weld[:, None] == weld[None, :])
        | related
        | related.T
        | np.isin(signature, m.exclude_signature)
    )
    return np.argwhere(np.triu(block & (ids[:, None] != ids[None, :]), k=1))


def builder(m):
    import mujoco as mj

    b = newton.ModelBuilder()
    # The only mocap body is a non-colliding goal marker.
    bodies = np.flatnonzero((m.body_mocapid < 0) & (np.arange(m.nbody) > 0))
    geom = np.flatnonzero((m.geom_contype != 0) | (m.geom_conaffinity != 0))
    assert np.all(m.body_mocapid[m.geom_bodyid[geom]] < 0)
    assert np.all(m.body_jntnum <= 1) and np.all(m.qpos0[:29] == 0)
    np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(29))
    ids = {0: -1}
    tree = {}
    for i in bodies:
        i = int(i)
        r = rot(m.body_iquat[i]).as_matrix()
        inertia = r @ np.diag(m.body_inertia[i]) @ r.T
        base = transform(m.body_pos[i], m.body_quat[i])
        child = b.add_link(
            xform=base,
            mass=float(m.body_mass[i]),
            com=wp.vec3(*m.body_ipos[i]),
            inertia=wp.mat33(*inertia.flatten()),
            lock_inertia=True,
            label=m.body(i).name,
            is_kinematic=bool(m.body_weldid[i] == 0),
        )
        ids[i] = child
        parent = ids[m.body_parentid[i]]
        j = m.body_jntadr[i]
        if j < 0:
            joint = b.add_joint_fixed(parent, child, parent_xform=base, collision_filter_parent=False)
        elif m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            assert parent == -1
            joint = b.add_joint_free(child, collision_filter_parent=False)
        else:
            assert m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE and j < 29
            p = m.jnt_pos[j]
            anchor = transform(m.body_pos[i] + rot(m.body_quat[i]).apply(p), m.body_quat[i])
            joint = b.add_joint_revolute(
                parent,
                child,
                parent_xform=anchor,
                child_xform=transform(p),
                axis=wp.vec3(*m.jnt_axis[j]),
                target_ke=float(m.actuator_gainprm[j, 0]),
                target_kd=float(-m.actuator_biasprm[j, 2]),
                damping=float(m.dof_damping[j]),
                friction=float(m.dof_frictionloss[j]),
                armature=float(m.dof_armature[j]),
                limit_lower=float(m.jnt_range[j, 0]) if m.jnt_limited[j] else None,
                limit_upper=float(m.jnt_range[j, 1]) if m.jnt_limited[j] else None,
                effort_limit=float(m.actuator_forcerange[j, 1]),
                collision_filter_parent=False,
                label=m.joint(j).name,
            )
        tree.setdefault(m.body_rootid[i], []).append(joint)
    for joints in tree.values():
        b.add_articulation(joints)
    for g in geom:
        kind = mj.mjtGeom(m.geom_type[g]).name.removeprefix("mjGEOM_").lower()
        x, y, z = map(float, m.geom_size[g])
        args = {
            "body": ids[m.geom_bodyid[g]],
            "xform": transform(m.geom_pos[g], m.geom_quat[g]),
            "cfg": b.ShapeConfig(density=0.0, gap=0.0, margin=0.0, mu=float(m.geom_friction[g, 0])),
        }
        if kind == "mesh":
            k = m.geom_dataid[g]
            first = m.mesh_vertadr[k]
            vertices = m.mesh_vert[first : first + m.mesh_vertnum[k]]
            b.add_shape_convex_hull(**args, mesh=hull(vertices.tobytes()))
        elif kind == "box":
            b.add_shape_box(**args, hx=x, hy=y, hz=z)
        elif kind == "sphere":
            b.add_shape_sphere(**args, radius=x)
        elif kind == "cylinder":
            b.add_shape_cylinder(**args, radius=x, half_height=y)
        elif kind == "capsule":
            b.add_shape_capsule(**args, radius=x, half_height=y)
        elif kind == "plane":
            b.add_shape_plane(**args, width=0.0, length=0.0)
        else:
            raise ValueError(kind)
    assert len(b.shape_body) == len(geom)
    for a, c in excluded(m, geom):
        b.add_shape_collision_filter_pair(int(a), int(c))
    return b, bodies


def maximal_source(ep):
    m = restore_model(ep.root, ep.cfg)
    b, ids = builder(m)

    def xyz(key):
        return ep.stack(key).reshape(len(ep.frames), m.nbody, -1)

    pose = np.concatenate([xyz("xpos"), xyz("xquat")[:, :, [1, 2, 3, 0]]], axis=2)
    # MuJoCo cvel is measured at the subtree COM of the root. Shift it to each link's COM.
    v = xyz("cvel")
    offset = xyz("xipos") - xyz("subtree_com")[:, ep.spec["root"]]
    twist = np.concatenate([v[:, :, 3:] + np.cross(v[:, :, :3], offset), v[:, :, :3]], axis=2)
    ctrl = ep.raw["ctrl"][ep.times]
    effort = ep.raw["applied"][ep.times]
    q = ep.raw["qpos"][ep.times, :29]
    v = ep.raw["qvel"][ep.times, :29]
    actual = ep.stack("qfrc_actuator")
    kp = m.actuator_gainprm[:, 0]
    kd = -m.actuator_biasprm[:, 2]
    assert np.all(effort[:, 29:] == 0) and np.all(actual[:, 29:] == 0) and np.all(kp > 0)
    assert np.all(m.actuator_forcelimited) and not np.any(m.actuator_ctrllimited)
    torque = kp * (ctrl - q) - kd * v
    np.testing.assert_allclose(np.clip(torque, *m.actuator_forcerange.T), actual[:, :29], rtol=0, atol=1.0e-9)
    # MuJoCo saturates the actuator before adding qfrc_applied. Match only at the sampled state.
    target = q + (actual[:, :29] + effort[:, :29] + kd * v) / kp
    np.testing.assert_allclose(kp * (target - q) - kd * v, actual[:, :29] + effort[:, :29], rtol=0, atol=1.0e-9)
    return Source(
        name=ep.cfg["name"],
        kind="scene",
        builder=b,
        poses=pose[:, ids].astype("f"),
        twists=twist[:, ids].astype("f"),
        targets=target.astype("f"),
        armature=True,
        bodies=len(ids),
        contact_radius=0.0,
        gravity=tuple(m.opt.gravity),
    )


def check_fk(ep, src):
    n = src.builder.finalize(device="cpu")
    state = n.state()
    q = ep.raw["qpos"][ep.times].copy()
    v = ep.raw["qvel"][ep.times].copy()
    for j, k in enumerate(range(29, q.shape[1], 7)):
        start = 29 + j * 6
        quat = q[:, k + 3 : k + 7][:, [1, 2, 3, 0]]
        q[:, k + 3 : k + 7] = quat
        r = Rotation.from_quat(quat)
        omega = r.apply(v[:, start + 3 : start + 6])
        v[:, start + 3 : start + 6] = omega
        child = int(
            n.joint_child.numpy()[
                np.flatnonzero(
                    (n.joint_q_start.numpy()[: n.joint_count] == k)
                    & (n.joint_type.numpy() == int(newton.JointType.FREE))
                )[0]
            ]
        )
        v[:, start : start + 3] += np.cross(omega, r.apply(n.body_com.numpy()[child]))
    err = np.zeros(3)
    for i in range(len(ep.frames)):
        n.joint_q.assign(q[i])
        n.joint_qd.assign(v[i])
        newton.eval_fk(n, n.joint_q, n.joint_qd, state)
        pose = state.body_q.numpy()
        ref = src.poses[i]
        sign = np.sign((pose[:, 3:] * ref[:, 3:]).sum(-1, keepdims=True))
        err = np.maximum(
            err,
            [
                abs(pose[:, :3] - ref[:, :3]).max(),
                abs(pose[:, 3:] - sign * ref[:, 3:]).max(),
                abs(state.body_qd.numpy() - src.twists[i]).max(),
            ],
        )
    return err
