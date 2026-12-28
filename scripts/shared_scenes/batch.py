# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Generate each scene and seed independently. A failed worker fails the whole run."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from native_replay import replay
from record import SPLIT, record
from scene import TASKS


def generate(pair):
    folder, seed = pair
    record(folder, seed)
    replay(folder, seed)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--first", type=int, default=0)
    args = parser.parse_args()
    pairs = [(args.bank / name, j) for j in SPLIT if j >= args.first for name in args.tasks]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(generate, pairs))
