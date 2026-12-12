#!/usr/bin/env bash
# Usage: launch.sh RUNTIME NEW_OUTPUT PRIVATE_CACHE [additional trainer options]
set -euo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
runtime=$(realpath "$1")
output=$(realpath -m "$2")
cache=$(realpath -m "$3")
shift 3
source /home/horde/Code/AI-Docs/Envs/scripts/gpu-claim.sh "${GPU_AGENT:-nedo-rigid-training}" "${GPU_MODE:-compete}"
if [[ -n ${BENCH_GPU:-} && $CUDA_VISIBLE_DEVICES != "$BENCH_GPU" ]]; then
    echo "The requested benchmark GPU is unavailable under the compete claim." >&2
    exit 75
fi
if (( ${BENCH_RANKS:-1} > 1 )); then
    # Acquire no locks in compete mode. Select only GPUs without compute processes.
    busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
    free=()
    while IFS=', ' read -r gpu uuid; do
        if [[ $busy != *"$uuid"* && $(_gpu_is_locked "$gpu") == 1 ]]; then
            free+=("$gpu")
        fi
    done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
    if (( ${#free[@]} < BENCH_RANKS )); then
        echo "Only ${#free[@]} free GPUs for $BENCH_RANKS ranks." >&2
        exit 75
    fi
    devices=("${free[@]:0:BENCH_RANKS}")
    if [[ -n ${BENCH_DEVICES:-} ]]; then
        IFS=, read -ra devices <<< "$BENCH_DEVICES"
        [[ ${#devices[@]} == "$BENCH_RANKS" ]]
        for gpu in "${devices[@]}"; do [[ " ${free[*]} " == *" $gpu "* ]] || exit 75; done
    fi
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${devices[*]}")
    export CUDA_VISIBLE_DEVICES
    echo "Distributed benchmark GPUs $CUDA_VISIBLE_DEVICES"
fi
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
cd "$runtime"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$runtime"
export NEWTON_CACHE_PATH="$cache/newton" WARP_CACHE_PATH="$cache/warp" XDG_CACHE_HOME="$cache" CUDA_CACHE_PATH="$cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" MPLCONFIGDIR="$cache/mpl" GIT_PYTHON_REFRESH=quiet
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_MAX_NCHANNELS=1 NCCL_BUFFSIZE=65536
export BENCH_DRIVER="$script_dir/measure.py" PYTHON="$script_dir/torchrun.sh"
exec bash experiments/rigid/retrain_astra.sh baseline "$output" "${BANK:?training bank required}" --scale-carry-ratio 100000000 --scale-response log-reciprocal --pose-guess mixed "$@"
