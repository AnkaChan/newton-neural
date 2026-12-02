#!/usr/bin/env bash
# Prepare a dedicated replay environment from public repositories.
set -euo pipefail
study_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$study_dir/../.." && pwd)"
lab_dir="$study_dir/runtime/IsaacLab"
lab_revision=1dc8a6c39e4196a978710e0e49cde832194ccd1b
mkdir -p "$study_dir/runtime"
if [[ ! -d "$lab_dir" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --single-branch --branch codex/neio-alphanist-replay \
        https://github.com/ooctipus/IsaacLab.git "$lab_dir"
fi
if [[ "$(git -C "$lab_dir" rev-parse HEAD)" != "$lab_revision" ]]; then
    echo "Isaac Lab checkout differs from the measured replay revision: $lab_revision" >&2
    exit 1
fi
git -C "$lab_dir" lfs install --local
git -C "$lab_dir" lfs pull --include='source/isaaclab_tasks/isaaclab_tasks/contrib/nist/assets/**,source/isaaclab_tasks/isaaclab_tasks/contrib/nist/checkpoints/**'
uv sync --directory "$lab_dir" --locked
# The measured runtime used upstream MJWarp #1722, newer than Isaac Lab's lock.
uv pip install --python "$lab_dir/.venv/bin/python" --no-deps \
    'mujoco-warp @ git+https://github.com/google-deepmind/mujoco_warp.git@18daa9abc88ec2b11c1676e93ab030e2defb9943'
uv pip install --python "$lab_dir/.venv/bin/python" --no-deps -e "$repo_dir"
curl --fail --location --silent --show-error \
    https://raw.githubusercontent.com/AnkaChan/newton/2aff9356f40973bcf9742ddbcce4e864ebe31755/experiments/neio-reference/checkpoints/rigid_e/weights_270000.pt \
    -o "$study_dir/runtime/legacy.pt"
uv run --no-project --python "$lab_dir/.venv/bin/python" python "$study_dir/check_runtime.py" --isaaclab "$lab_dir"
