# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Audit every sampled solve against the HARP WASM reference."""

import argparse
import json
from pathlib import Path

import numpy as np
from harp.elliptic import ReducedBatch
from harp.scene_io import COUNTS, Episode


def reduced(root, name, index, device):

    ep = Episode(root, name, index)
    errs = []
    for i in range(0, len(ep.frames), 12):
        batch = ReducedBatch(ep, np.arange(i, i + 12), device=device)
        errs.append(batch.validate())
    error = np.max(errs, axis=0)
    print("REDUCED", name, index, len(ep.frames), ep.spec["maxDelta"], *error)
    if not (error < 1e-7).all():
        raise ValueError((name, index, error))
    return {"errors": error.tolist(), "max_acceleration_delta": ep.spec["maxDelta"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--names", choices=list(COUNTS), nargs="+", default=list(COUNTS))
    parser.add_argument("--available", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for name in args.names:
        for i in range(COUNTS[name]):
            target = args.base / "checks" / name / f"{i}.json"
            if args.available and not (args.base / "assembly" / name / f"{i}.json").exists():
                continue
            if args.resume and target.exists():
                continue
            report = reduced(args.base, name, i, args.device)
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
