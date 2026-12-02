#!/usr/bin/env bash
# Run one configuration or the complete seven-configuration comparison.
set -euo pipefail
study_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
lab_dir="${ALPHANIST_LAB:-$study_dir/runtime/IsaacLab}"
replay_python="${ALPHANIST_PYTHON:-$lab_dir/.venv/bin/python}"
export PYTHONUNBUFFERED=1
mkdir -p "$study_dir/results"
selection="${1:-all}"
if (( $# )); then shift; fi
case "$selection" in
    all|mjwarp) ;;
    legacy|pr2)
        iterations="${1:-60}"
        if (( $# )); then shift; fi
        if [[ ! "$iterations" =~ ^[0-9]+$ ]]; then
            echo "Usage: run.sh [all|mjwarp|legacy ITERATIONS|pr2 ITERATIONS] [replay options]" >&2
            exit 2
        fi
        ;;
    *) echo "Usage: run.sh [all|mjwarp|legacy ITERATIONS|pr2 ITERATIONS] [replay options]" >&2; exit 2 ;;
esac
uv run --no-project --python "$replay_python" python "$study_dir/check_runtime.py" --isaaclab "$lab_dir"
run_one() {
    local solver="$1" budget="$2"
    shift 2
    local name="$solver-$budget"
    if [[ "$solver" == mjwarp ]]; then name=mjwarp; fi
    uv run --no-project --python "$replay_python" python "$study_dir/replay.py" \
        --isaaclab "$lab_dir" --solver "$solver" --iterations "$budget" --precision fp32 --history clear \
        --duration-s 14 --seed 42 --output "$study_dir/results/$name.json" \
        presets=newton_mjwarp env.sim.physics.num_substeps=2 visualizer=none "$@" \
        2>&1 | tee "$study_dir/results/$name.log"
}
if [[ "$selection" == all ]]; then
    run_one mjwarp 0 "$@"
    for solver in legacy pr2; do
        for budget in 10 30 60; do run_one "$solver" "$budget" "$@"; done
    done
elif [[ "$selection" == mjwarp ]]; then
    run_one mjwarp 0 "$@"
else
    run_one "$selection" "$iterations" "$@"
fi
