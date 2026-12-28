# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Replay recorded controls with only NumPy and MuJoCo installed. Compare the entire state at every step."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def replay(folder, seed, show=False):
    """Check all steps against a fresh mj_step rollout without any state correction."""

    import mujoco as mj

    manifest = json.loads((folder / "model.json").read_text())
    path = folder / "native.mjb"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["model"]:
        raise ValueError(f"Native model hash mismatch in {folder}")
    m = mj.MjModel.from_binary_path(str(path))
    d = mj.MjData(m)
    with np.load(folder / f"{seed:02}.npz") as raw:
        x = {k: raw[k] for k in ("qpos", "qvel", "ctrl", "warm", "qacc")}
    d.qpos[:] = x["qpos"][0]
    d.qvel[:] = x["qvel"][0]
    d.qacc_warmstart[:] = x["warm"][0]
    if show:
        import mujoco.viewer

        window = mujoco.viewer.launch_passive(m, d)
        window.cam.lookat[:] = [0.0, 0.0, 0.20]
        window.cam.distance = 1.6
    try:
        start = time.monotonic()
        for k, cmd in enumerate(x["ctrl"]):
            for key, actual in (("qpos", d.qpos), ("qvel", d.qvel), ("warm", d.qacc_warmstart)):
                if not np.array_equal(x[key][k], actual):
                    raise ValueError((folder, seed, k, key, abs(actual - x[key][k]).max()))
            d.ctrl[:] = cmd
            mj.mj_step(m, d)
            if not np.array_equal(x["qacc"][k], d.qacc):
                raise ValueError((folder, seed, k, "acceleration"))
            if show and k % 16 == 0:
                if not window.is_running():
                    return
                window.sync()
                time.sleep(max(0, start + d.time - time.monotonic()))
    finally:
        if show:
            window.close()
    print("REPLAY", folder.name, seed, len(x["ctrl"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int, nargs="?", default=0)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    replay(args.folder, args.seed, args.show)
