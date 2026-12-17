#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# Replay the bundled G2 optimizer, or select the original plain model explicitly.
set -euo pipefail
cd "$(dirname "$0")/../.."
study="$PWD/scripts/alphanist"
lab="${ALPHANIST_LAB:-$study/runtime/IsaacLab}"
options=()
plain=false
solver=nedo
precision=fp32
benchmark_steps=0
for arg in "$@"; do
    case "$arg" in
        --check) options+=(--check-optimizer) ;;
        --plain) plain=true ;;
        --fast-inference) options+=(--fast-inference); precision=fp16 ;;
        --benchmark) benchmark_steps=100 ;;
        --mjwarp) solver=mjwarp ;;
        --line-search|--acceleration-scale|--displacement-scale) options+=("$arg") ;;
        *) echo "Usage: bash scripts/alphanist/run.sh [--benchmark] [--mjwarp | [--check] [--fast-inference | --line-search] [--plain | --displacement-scale | --acceleration-scale]]" >&2; exit 2 ;;
    esac
done
if [[ $solver == mjwarp && ( $plain == true || ${#options[@]} != 0 ) ]]; then
    echo "--mjwarp only accepts --benchmark." >&2
    exit 2
fi
if [[ ! -x "$lab/.venv/bin/python" ]]; then
    echo "Run bash scripts/alphanist/setup.sh first." >&2
    exit 1
fi
if [[ $plain == true ]]; then
    weights=newton_neural/_src/nedo/weights/alphanist_plain_96_500k.pt
    echo "81bb69be445e0f281a4cc3711a48a2f5d1fee74d73e211ace9eb5f541872dccb  $weights" | sha256sum --check
    options+=(--nedo-checkpoint "$PWD/$weights" --embodied plain --latent-size 96 --history clear
              --root-weights separate --scale-scope embodiment --iterations 30)
fi
export PYTHONPATH="$PWD:$study"
python_cmd=(uv run --no-project -- "$lab/.venv/bin/python")
"${python_cmd[@]}" "$study/check_runtime.py" --isaaclab "$lab"
out="$study/results/replay-$(date -u +%Y%m%d-%H%M%S)-$$.json"
"${python_cmd[@]}" "$study/replay.py" \
    --isaaclab "$lab" --solver "$solver" --comparison pipelines --num_envs 256 \
    --seed 42 --duration-s 14 --benchmark-steps "$benchmark_steps" --precision "$precision" \
    "${options[@]}" --output "$out" \
    presets=newton_mjwarp env.sim.physics.num_substeps=2 visualizer=none
if [[ -f "$out" ]]; then
    echo "Replay results in $out"
fi
