# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Record complete native trajectories and measured contacts, including unsuccessful attempts."""

import json
from pathlib import Path

import numpy as np
from compile_scene import digest
from motion import rollout
from native_replay import replay
from scene import TASKS, H

SPLIT = {
    0: "development",
    **dict.fromkeys(range(1, 17), "train"),
    **dict.fromkeys(range(17, 21), "validation"),
    **dict.fromkeys(range(21, 25), "test"),
    25: "stress",
    26: "stress",
    **dict.fromkeys(range(27, 31), "holdout"),
}


def params(name, seed):
    if seed == 0:
        return np.zeros(2), np.zeros(2), 1.0
    rng = np.random.default_rng([1228, *name.encode(), seed])
    shift = rng.uniform(-0.012, 0.012, 2)
    error = rng.uniform(-0.0015, 0.0015, 2)
    if SPLIT[seed] == "stress":
        error[1] = 0.013 if seed == 25 else -0.013
    return shift, error, float(rng.uniform(0.94, 1.14))


def load(folder):
    import mujoco as mj

    meta = json.loads((folder / "model.json").read_text())
    path = folder / "native.mjb"
    if digest(path) != meta["model"]:
        raise ValueError(path)
    m = mj.MjModel.from_binary_path(str(path))
    assert m.opt.timestep == H and meta["task"]["name"] == folder.name
    return meta, m


def record(folder, seed):
    import mujoco as mj

    task = TASKS[folder.name]
    _meta, m = load(folder)
    part = m.body("part").id
    finger = {
        m.body(f"arm{i}_fr3_fr3_{side}finger").id: 2 * i + j
        for i in range(task.robots)
        for j, side in enumerate(("left", "right"))
    }
    owners = np.array([int(m.body(i).name[3]) if m.body(i).name.startswith("arm") else -1 for i in range(m.nbody)])
    other = part + 1 if m.nbody > part + 1 else -1
    frames = []
    wrench = np.zeros(6)

    def observe(k, label, d, warm):
        # Force is expressed in the contact frame and acts on geom[1].
        normal = np.zeros(len(finger))
        vertical = np.zeros(task.robots)
        cargo_normal = np.zeros(2)
        ground = second = external = inter = self_hit = active = 0
        for j in np.flatnonzero(d.contact.efc_address >= 0):
            c = d.contact[j]
            mj.mj_contactForce(m, d, j, wrench)
            if wrench[0] <= 1.0e-5:
                continue
            active += 1
            a, b = m.geom_bodyid[c.geom]
            if owners[a] >= 0 and owners[b] >= 0:
                if owners[a] != owners[b]:
                    inter += 1
                else:
                    self_hit += 1
            if task.name == "load" and other in (a, b):
                hand = b if a == other else a
                if finger.get(hand, -1) >= 2:
                    cargo_normal[finger[hand] - 2] += wrench[0]
            if part in (a, b):
                source = b if a == part else a
                if source in finger:
                    idx = finger[source]
                    normal[idx] += wrench[0]
                    vertical[idx // 2] += (1 if b == part else -1) * (wrench[:3] @ c.frame.reshape(3, 3)[:, 2])
                if source == 0:
                    ground += 1
                if source == other:
                    second += 1
            if 0 in (a, b) and (owners[a] >= 0 or owners[b] >= 0):
                external += 1
        frames.append(
            {
                "cargo_normal": cargo_normal,
                "qpos": d.qpos.copy(),
                "qvel": d.qvel.copy(),
                "ctrl": d.ctrl.copy(),
                "warm": warm,
                "qacc": d.qacc.copy(),
                "phase": label,
                "normal": normal,
                "vertical": vertical,
                "ground": ground,
                "second": second,
                "inter": inter,
                "self_hit": self_hit,
                "external": external,
                "contacts": active,
                "depth": -d.contact.dist.min(initial=0.0),
                "rows": d.nefc,
                "part": d.xpos[part].copy(),
                "up": d.xmat[part, 8],
                "aux": d.xpos[other].copy() if other >= 0 else np.zeros(3),
                "effort": d.qfrc_actuator[: m.nu].copy(),
            }
        )

    shift, error, pace = params(task.name, seed)
    rollout(m, task, shift, observe, error=error, pace=pace)
    arrays = {k: np.asarray([row[k] for row in frames]) for k in frames[0]}
    out = folder / f"{seed:02}.npz"
    if out.exists():
        raise FileExistsError(out)
    np.savez(out, seed=seed, split=SPLIT[seed], shift=shift, error=error, pace=pace, **arrays)
    print(
        "RECORDED",
        out,
        len(frames),
        arrays["part"][-1].round(5),
        arrays["depth"].max().round(5),
        arrays["inter"].sum(),
        arrays["self_hit"].sum(),
        arrays["external"].sum(),
    )


if __name__ == "__main__":
    import sys

    for name in sys.argv[3:]:
        folder = Path(sys.argv[1]) / name
        seed = int(sys.argv[2])
        record(folder, seed)
        replay(folder, seed)
