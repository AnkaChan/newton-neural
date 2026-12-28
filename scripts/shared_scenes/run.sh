#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../.." && pwd)
workspace=$(dirname -- "$repo")
bank=${SCENE_BANK:-$workspace/release}
source "$here/env.sh"
python_path=${SCENE_PYTHON:-${SCENE_RUNTIME:+$SCENE_RUNTIME/.venv/bin/}python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run_python() { uv run --offline --no-project -- "$python_path" -u "$@"; }
action=${1:-list}
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
    reduced|maximal) run_python "$here/check_$action.py" "$bank" "$@" ;;
    generate)
        output=${1:?Supply a new output directory}
        if [[ -e "$output" ]]; then echo "Output path already exists" >&2; exit 1; fi
        run_python "$here/compile_scene.py" "$output"
        run_python "$here/batch.py" "$output" --workers "${WORKERS:-6}"
        run_python "$here/pack.py" "$output"/*
        run_python "$here/audit.py" "$output"
        run_python "$here/review.py" "$output" verify
        ;;
    gallery) run_python "$here/gallery.py" "$bank" "${1:?Supply site directory}" "${2:?Supply three package path}" ;;
    *) run_python "$here/review.py" "$bank" "$action" "$@" ;;
esac
