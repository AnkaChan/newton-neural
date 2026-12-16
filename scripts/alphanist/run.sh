#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# Check the demo inputs or replay the trained AlphaNIST solver without training.
set -euo pipefail
cd "$(dirname "$0")/../.."
study="$PWD/scripts/alphanist"
lab="$study/runtime/IsaacLab"
weights=newton_neural/_src/nedo/weights/alphanist_plain_96_500k.pt
if (( $# > 1 )) || [[ $# == 1 && $1 != --check ]]; then
    echo "Usage: bash scripts/alphanist/run.sh [--check]" >&2
    exit 2
fi
if [[ ! -x "$lab/.venv/bin/python" ]]; then
    echo "Run bash scripts/alphanist/setup.sh first." >&2
    exit 1
fi
export PYTHONPATH="$PWD:$study"
python_cmd=(uv run --no-project -- "$lab/.venv/bin/python")
echo "81bb69be445e0f281a4cc3711a48a2f5d1fee74d73e211ace9eb5f541872dccb  $weights" | sha256sum --check
"${python_cmd[@]}" "$study/check_runtime.py" --isaaclab "$lab"
if [[ ${1:-} == --check ]]; then
    "${python_cmd[@]}" - "$weights" <<'PY'
import sys
import torch
from embodied import EmbodiedOptimizer

net = EmbodiedOptimizer("plain", sys.argv[1], latent_size=96, history="clear")
print("Loaded optimizer weights for", ", ".join(net.weights.metadata["owners"]))
if not torch.cuda.is_available():
    raise SystemExit("The replay needs a CUDA GPU. Check the NVIDIA driver.")
print("GPU", torch.cuda.get_device_name(0))
PY
    exit 0
fi
out="$study/results/replay-$(date -u +%Y%m%d-%H%M%S)-$$.json"
"${python_cmd[@]}" "$study/replay.py" \
    --isaaclab "$lab" --solver nedo --comparison pipelines --num_envs 256 \
    --seed 42 --duration-s 14 --iterations 30 --benchmark-steps 0 --precision fp32 \
    --embodied plain --latent-size 96 --history clear --scale-scope embodiment --root-weights separate \
    --nedo-checkpoint "$PWD/$weights" --output "$out" \
    presets=newton_mjwarp env.sim.physics.num_substeps=2 visualizer=none
echo "Replay results in $out"
