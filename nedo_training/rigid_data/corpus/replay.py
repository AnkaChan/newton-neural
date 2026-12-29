# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# The two trainers install separate optional runtimes.
# ruff: noqa: PLC0415
"""Rebuild one layout at a time from the sampled states and controls in the external corpus."""

from collections import defaultdict

import numpy as np

from ..core import LENGTH
from .bank import read


def _restore(model, data, state, step):
    import mujoco as mj

    mj.mj_resetData(model, data)
    data.time = step * model.opt.timestep
    data.qpos[:], data.qvel[:], data.qacc_warmstart[:], data.ctrl[:] = np.split(
        state, [model.nq, model.nq + model.nv, model.nq + 2 * model.nv]
    )


def reduced_arrays(model, states, starts):
    """Emit the same pre-integration state and packed constraint rows as shared_scenes/pack.py."""
    import mujoco as mj

    d = mj.MjData(model)
    fields = defaultdict(list)
    rows = ("J", "type", "D", "aref", "frictionloss")
    for state, step in zip(states, starts, strict=True):
        _restore(model, d, state, step)
        for _ in range(LENGTH):
            fields["qpos"].append(d.qpos.copy())
            fields["qacc_warmstart"].append(d.qacc_warmstart.copy())
            # mj_step leaves the assembled system from before the Euler update in d.
            mj.mj_step(model, d)
            for name in ("ne", "nf", "nefc", "M", "qacc_smooth", "qfrc_smooth"):
                fields[name].append(np.array(getattr(d, name)))
            for name in rows:
                a = getattr(d, "efc_" + name)
                if name == "J":
                    if mj.mj_isSparse(model):
                        dense = np.zeros((d.nefc, model.nv))
                        if d.nefc:
                            mj.mju_sparse2dense(dense, a, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
                        a = dense
                    fields[name].append(a.reshape(-1, model.nv).astype(np.float32))
                else:
                    fields[name].append(a.copy())
    out = {}
    for key, values in fields.items():
        a = np.concatenate(values) if key in rows else np.asarray(values)
        out[key] = a.astype(np.int32 if a.dtype.kind in "iu" else np.float32, copy=False)
        if not np.isfinite(out[key]).all():
            raise ValueError(f"Nonfinite {key}")
    return out


def maximal_source(name, xml, model, states, starts):
    import mujoco as mj
    import newton
    from leco._src.rigid.assets import Source

    b = newton.ModelBuilder()
    b.add_mjcf(xml)
    # Newton defaults to a 10 cm search gap, wider than many complete bodies.
    radius = 0.001 if name == "pi_dominoes" else 0.005
    b.shape_gap[:] = [radius] * b.shape_count
    bodies = [model.body(label.split("/")[-1]).id for label in b.body_label]
    joints = [model.joint(label.split("/")[-1]).id for label in b.joint_label]
    if sorted(bodies) != list(range(1, model.nbody)) or sorted(joints) != list(range(model.njnt)):
        raise ValueError("Incomplete Newton import")
    np.testing.assert_allclose(b.body_mass, model.body_mass[bodies], rtol=1e-5)
    actuators = {int(j): i for i, j in enumerate(model.actuator_trnid[:, 0])}
    driven = [j for j in joints if model.jnt_type[j] != mj.mjtJoint.mjJNT_FREE]
    d = mj.MjData(model)
    jp, jr = np.zeros((2, 3, model.nv))
    poses = np.empty((len(states), len(bodies), 7), np.float32)
    twists = np.empty((len(states), len(bodies), 6), np.float32)
    targets = np.zeros((len(states), len(driven)), np.float32)
    for k, (state, step) in enumerate(zip(states, starts, strict=True)):
        _restore(model, d, state, step)
        mj.mj_forward(model, d)
        poses[k] = np.c_[d.xpos[bodies], d.xquat[bodies][:, [1, 2, 3, 0]]]
        for i, bid in enumerate(bodies):
            mj.mj_jacBodyCom(model, d, jp, jr, bid)
            twists[k, i, :3] = jp @ d.qvel
            twists[k, i, 3:] = jr @ d.qvel
        for i, j in enumerate(driven):
            if j in actuators:
                targets[k, i] = d.ctrl[actuators[j]]
    return Source(
        name=name,
        kind="scene",
        builder=b,
        poses=poses,
        twists=twists,
        targets=targets,
        armature=True,
        contact_radius=radius,
        bodies=len(bodies),
        gravity=(0.0, 0.0, -9.81),
    )


class Replay:
    """Allocate one native batch for an episode. Retain it until the shared reader changes group."""

    def __init__(self, root, first, solver, network, device, size):
        xml, m, states, self.starts = read(root, first)
        self.solver = solver
        self.dt = first.dt
        if solver == "reduced":
            from asset_replay import RecordedProblem

            self.arrays = reduced_arrays(m, states, self.starts)
            self.batch = RecordedProblem(xml, max(1, int(self.arrays["nefc"].max())), size, network, device)
        else:
            from adapters import MaximalBatch

            src = maximal_source(first.task, xml, m, states, self.starts)
            self.batch = MaximalBatch(src, network, size, str(device), timestep=first.dt)

    def load(self, windows):
        ids = np.asarray([w.index for w in windows])
        if any(w.dt != self.dt or w.index < 0 or self.starts[w.index] != w.start for w in windows):
            raise IndexError("Mismatched corpus window")
        if self.solver == "maximal":
            return self.batch.reset(ids)
        from asset_replay import RecordedWindow

        return RecordedWindow(self.batch, self.arrays, ids)
