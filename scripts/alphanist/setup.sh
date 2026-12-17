#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# Install the pinned AlphaNIST task and policy into a local Isaac Lab environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
study="$PWD/scripts/alphanist"
lab="$study/runtime/IsaacLab"
revision=1dc8a6c39e4196a978710e0e49cde832194ccd1b
unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV PYTHONPATH
git lfs version
uv --version
if [[ ! -e "$lab" ]]; then
    mkdir -p "$study/runtime"
    GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --depth 1 --branch codex/neio-alphanist-replay \
        https://github.com/ooctipus/IsaacLab.git "$lab"
    if [[ $(git -C "$lab" rev-parse HEAD) != "$revision" ]]; then
        git -C "$lab" fetch --depth 1 origin "$revision"
        GIT_LFS_SKIP_SMUDGE=1 git -C "$lab" checkout --detach "$revision"
    fi
fi
if [[ ! -d "$lab/.git" || $(git -C "$lab" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected Isaac Lab $revision at $lab. Use a fresh demo checkout." >&2
    exit 1
fi
git -C "$lab" lfs install --local
nist=source/isaaclab_tasks/isaaclab_tasks/contrib/nist
git -C "$lab" lfs pull --include="$nist/assets/**,$nist/checkpoints/**"
uv sync --locked --directory "$lab" --python 3.12.13
uv pip install --python "$lab/.venv/bin/python" --no-deps \
    'mujoco-warp @ git+https://github.com/google-deepmind/mujoco_warp.git@18daa9abc88ec2b11c1676e93ab030e2defb9943' -e "$PWD"
ALPHANIST_LAB="$lab" bash "$study/run.sh" --check
