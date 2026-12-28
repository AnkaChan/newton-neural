#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
bank=${HARP_BANK:-$(dirname -- "$repo")/harp}
source "$here/../env.sh"
python_path=${SCENE_PYTHON:-${SCENE_RUNTIME:+$SCENE_RUNTIME/.venv/bin/}python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run_python() { uv run --offline --no-project -- "$python_path" -u "$@"; }
action=${1:-list}
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
    fetch) run_python "$here/fetch.py" "$bank" "$@" ;;
    collect|assemble|rerun)
        run_python "$here/fetch.py" "$bank" --verify
        if [[ "$action" == assemble ]]; then export ASSEMBLE=1; else unset ASSEMBLE; fi
        modules=("$HOME"/.cache/uv/archive-v0/*/playwright/driver/package)
        browsers=("$HOME"/.cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell)
        export PW=${PW:-${modules[0]}} CHROME=${CHROME:-${browsers[0]}}
        selection=()
        if [[ "$action" == rerun ]]; then selection=("${1:?Supply an episode such as fmb9/0}"); fi
        uv run --offline --no-project -- node "$here/collect.cjs" "$bank" "${selection[@]}"
        ;;
    reduced) run_python "$here/verify.py" "$bank" "$@" ;;
    consumers) run_python "$here/consumers.py" "$bank" "${G2_CHECKPOINT:?Set G2_CHECKPOINT for the G2 check}" "$@" ;;
    catalog) run_python "$here/catalog.py" "$bank" ;;
    verify)
        run_python "$here/fetch.py" "$bank" --verify
        (cd "$bank" && uv run --offline --no-project -- sha256sum --quiet -c review/SHA256SUMS)
        run_python "$here/verify.py" "$bank" "$@"
        ;;
    list) uv run --offline --no-project -- cat "$bank/review/episodes.csv" ;;
    serve)
        port=${1:-18744}
        echo "http://127.0.0.1:$port/review/"
        run_python -m http.server "$port" --directory "$bank" --bind 127.0.0.1
        ;;
    *) echo "Use fetch, collect, rerun, assemble, reduced, consumers, catalog, verify, list or serve" >&2; exit 2 ;;
esac
