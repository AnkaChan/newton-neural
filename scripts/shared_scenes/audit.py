# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Score attempts from the full-rate record. Quality flags never delete a trajectory."""

import json
from pathlib import Path

import numpy as np
from record import SPLIT, load
from scene import TASKS, H


def sustained(mask, ms=100):
    n = round(ms * 0.001 / H)
    return bool(np.any(np.convolve(mask.astype(int), np.ones(n, dtype=int), mode="valid") >= n))


def assess(meta, m, x):
    task = TASKS[meta["task"]["name"]]
    key = task.name
    p = x["part"]
    aux = x["aux"]
    tail = slice(-round(0.15 / H), None)
    drawer = key in ("drawer", "load")
    height = 0.052 if drawer else task.half[2] + (0.046 if key == "stack" else 0.0)
    dist = np.linalg.norm(p - np.array([*task.goal, height]), axis=1)
    held = (x["normal"].reshape(len(p), task.robots, 2) > 0.05).all(axis=2)
    airborne = (p[:, 2] > 0.075) & (x["ground"] == 0)
    weight = m.body_mass[m.body("part").id] * 9.81
    support = held & (x["vertical"] > weight * 0.20) & airborne[:, None]
    checks = {
        "goal": dist[tail].max() < (0.003 if key == "socket" else 0.012),
        "settled": abs(x["qvel"][tail, m.nu :]).max() < 0.03,
        "clear": x["normal"][tail].max() < 0.05,
        "upright": x["up"][tail].min() > 0.99,
        "robot_clear": not (x["inter"] + x["self_hit"] + x["external"]).any(),
    }
    if not drawer and key not in ("push", "stack"):
        checks["table"] = sustained(x["ground"][tail] > 0)
    if key == "push":
        checks.update(
            impact=sustained(x["second"] > 0, 5),
            push=(x["normal"] > 0.05).any(),
            slider=np.linalg.norm(aux[-1] - [task.goal[0] + 0.048, task.goal[1], 0.022]) < 0.014,
        )
    elif drawer:
        checks.update(
            pulled=sustained(held[:, 0] & (x["phase"] == "pull")),
            cargo_inside=sustained(x["second"][tail] > 0)
            and np.all(abs(aux[tail] - p[tail] - [0.108, 0, -0.013]) < [0.058, 0.050, 0.003]),
        )
        if key == "load":
            checks.update(raised=sustained((aux[:, 2] > 0.09) & (x["cargo_normal"] > 0.05).all(1)))
    elif key in ("baton", "handover"):
        checks.update(
            donor=sustained(support[:, 0] & ~held[:, 1] & (x["phase"] == "present")),
            overlap=sustained(held.all(1) & airborne, 50),
            receiver=sustained(support[:, 1] & (x["normal"][:, :2].max(1) < 0.05) & (x["phase"] == "transport")),
        )
    elif key in ("carry", "payload"):
        checks.update(shared=sustained(support.all(1) & (x["phase"] == "transport"), 300))
        if key == "payload":
            checks.update(
                balanced=np.all(abs(aux - p - [0, 0, 0.043]) < [0.018, 0.012, 0.004])
                and sustained(x["second"][tail] > 0)
            )
    else:
        checks["lift"] = sustained(support[:, 0])
        if key == "stack":
            checks["base"] = sustained(x["second"][tail] > 0) and np.linalg.norm(aux[-1] - [*task.goal, 0.023]) < 0.006
        if key == "cylinder":
            checks["vertical"] = x["up"].min() > np.cos(np.deg2rad(10))
        if key == "divider":
            cross = abs(p[:, 1]) < 0.033
            checks["clearance"] = cross.any() and (p[cross, 2] > 0.064 + np.linalg.norm(task.half)).all()
    limit = m.jnt_range[: m.nu]
    q = x["qpos"][:, : m.nu]
    over = np.maximum(0, np.maximum(q - limit[:, 1], limit[:, 0] - q)).max()
    speed = (abs(x["qvel"][:, : m.nu]) / np.tile(meta["limit"], task.robots)).max()
    effort = (abs(x["effort"]) / m.jnt_actfrcrange[: m.nu, 1]).max()
    depth = x["depth"].max()
    flags = [
        k
        for k, v in {
            "position": over > 1.0e-6,
            "speed": speed > 1.001,
            "effort": effort > 1.001,
            "penetration": depth > 0.002,
            "robot_contact": not checks["robot_clear"],
        }.items()
        if v
    ]
    return {
        "seed": int(x["seed"]),
        "split": str(x["split"]),
        "steps": len(p),
        "success": bool(all(checks.values())),
        "failed": [k for k, v in checks.items() if not v],
        "flags": flags,
        "goal_mm": round(float(dist[-1] * 1000), 3),
        "depth_mm": round(float(depth * 1000), 4),
        "max_speed_fraction": float(speed),
        "max_effort_fraction": float(effort),
        "joint_excess": float(over),
        "peak_tilt_deg": float(np.rad2deg(np.arccos(np.clip(x["up"].min(), -1, 1)))),
        "shared_transport_fraction": float(support.all(1)[x["phase"] == "transport"].mean())
        if key in ("carry", "payload")
        else None,
        "support_ms": support.sum(0).tolist(),
        "contact_steps": int(np.count_nonzero(x["contacts"])),
        "peak_rows": int(x["rows"].max()),
        "shift": x["shift"].tolist(),
        "error": x["error"].tolist(),
        "pace": float(x["pace"]),
    }


def audit(folder):
    meta, m = load(folder)
    results = []
    for seed, split in SPLIT.items():
        with np.load(folder / f"{seed:02}.npz") as a:
            r = assess(meta, m, {k: a[k] for k in a.files})
            assert r["seed"] == seed and r["split"] == split
            results.append(r)
    (folder / "audit.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        folder.name,
        *(sum(r["success"] for r in results if r["split"] == s) for s in dict.fromkeys(SPLIT.values())),
        {k: sum(k in r["flags"] for r in results) for k in sorted({k for r in results for k in r["flags"]})},
        results[0]["failed"],
    )


if __name__ == "__main__":
    import sys

    for name in TASKS:
        audit(Path(sys.argv[1]) / name)
