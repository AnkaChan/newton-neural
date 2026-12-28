#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Source this file before importing the two adapters in an external trainer.
scene_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="${MAXIMAL_RUNTIME:+$MAXIMAL_RUNTIME:}${REDUCED_ROOT:+$REDUCED_ROOT:$REDUCED_ROOT/scripts/alphanist:}$scene_repo/scripts/shared_scenes:$scene_repo/nedo_training${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
if [[ -n ${SCENE_RUNTIME:-} && -d "$SCENE_RUNTIME/../compat/usr/local/cuda-13.0/compat" ]]; then
    export LD_LIBRARY_PATH="$SCENE_RUNTIME/../compat/usr/local/cuda-13.0/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
