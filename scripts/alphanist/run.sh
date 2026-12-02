#!/usr/bin/env bash
# Run both measured 60-update configurations in the dedicated environment.
set -euo pipefail
study_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
lab_dir="${ALPHANIST_LAB:-$study_dir/runtime/IsaacLab}"
replay_python="${ALPHANIST_PYTHON:-$lab_dir/.venv/bin/python}"
export PYTHONUNBUFFERED=1
mkdir -p "$study_dir/results"
uv run --no-project --python "$replay_python" python "$study_dir/check_runtime.py" --isaaclab "$lab_dir"
for solver in legacy pr2; do
    uv run --no-project --python "$replay_python" python "$study_dir/replay.py" \
        --isaaclab "$lab_dir" --solver "$solver" --iterations 60 --precision fp32 --history clear \
        --num_envs 64 --duration-s 14 --seed 42 --output "$study_dir/results/$solver.json" \
        presets=newton_mjwarp env.sim.physics.num_substeps=2 visualizer=none "$@" \
        2>&1 | tee "$study_dir/results/$solver.log"
done
