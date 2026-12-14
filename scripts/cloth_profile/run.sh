#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Start in the repository root with one idle CUDA device visible.
set -euo pipefail
pin=7fdfb8c074c44d8257089f992e37cb431ed58933
src="$PWD/.cache/nedo"
if [[ ! -d "$src" ]]; then
    uv run --no-project git init --quiet "$src"
    uv run --no-project git -C "$src" fetch --depth 1 https://github.com/zhojyu/nedo.git "$pin"
    uv run --no-project git -C "$src" checkout --quiet --detach "$pin"
fi
uv run --no-project git -C "$src" diff --exit-code "$pin" -- nedo
export PYTHONPATH="$src"
export WARP_CACHE_PATH="$PWD/.cache/warp"
export TRITON_CACHE_DIR="$PWD/.cache/triton"
export TRITON_DEFAULT_FP_FUSION=1
uv run --frozen --with scipy==1.18.1 --with trimesh==5.2.5 --with pyyaml==6.0.3 \
    python -u scripts/cloth_profile/run.py "$@"
