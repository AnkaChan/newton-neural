#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# Stage a new copy. Keep the original external runtime and all data banks unchanged.
set -euo pipefail
source_dir=$(realpath "${1:?supply the maximal training_runtime directory}")
target=$(realpath -m "${2:?supply a new output directory}")
data=$(cd "$(dirname "$0")/../../nedo_training/rigid_data" && pwd)
patch_file=$data/integrations/maximal-episodes.patch
if [[ -e "$target" || "$target/" == "$source_dir/"* ]]; then
    echo "Choose a new directory outside the source runtime." >&2
    exit 2
fi
patch --dry-run --batch --forward --fuzz=0 -p1 -d "$source_dir" < "$patch_file"
mkdir -p "$(dirname "$target")"
mkdir "$target"
# Copy only the training code. Large data and third-party assets stay at their original paths.
cp -a "$source_dir"/{*.py,*.sh,leco,nedo_placement,experiments,tests} "$target/"
patch --batch --forward --fuzz=0 -p1 -d "$target" < "$patch_file"
mkdir "$target/rigid_data"
cp "$data"/{__init__.py,episodes.py,scene_timing.csv} "$target/rigid_data/"
