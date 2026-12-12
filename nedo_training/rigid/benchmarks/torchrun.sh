#!/usr/bin/env bash
set -eu
[[ "$1" == -u && "$2" == train_rigid.py ]]
shift 2
exec "${NEIO_PYTHON:-python3}" -m torch.distributed.run --standalone --nproc-per-node="${BENCH_RANKS:-1}" "$BENCH_DRIVER" "$@"
