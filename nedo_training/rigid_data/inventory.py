# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""List the private bank inputs as metadata so each trainer can select and verify its own sources."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources(solver, folder):
    if solver == "reduced":
        spec = json.loads((folder / "manifest.json").read_text())
        for name, expected in sorted(spec["files"].items()):
            path = folder / f"{name}.npz"
            checksum = digest(path)
            if checksum != expected:
                raise ValueError(f"Unexpected data for {name}")
            with np.load(path, allow_pickle=False) as arrays:
                size = len(arrays["counts"])
            kind = "newton"
            if name in spec.get("interaction_layouts", []):
                kind = "interaction"
            if name in spec.get("grid_layouts", []):
                kind = "grid"
            if name == "hammer":
                kind = "hammer"
            yield name, kind, "window", size, checksum
    elif solver == "maximal":
        for path in sorted(folder.glob("*.json")):
            meta = json.loads(path.read_text())
            if not meta.get("ok"):
                continue
            if meta["name"] != path.stem:
                raise ValueError(path)
            data = path.with_suffix(".npz")
            with np.load(data, allow_pickle=False) as arrays:
                size = len(arrays["poses"])
                if size != meta["frames"] or size != len(arrays["twists"]) or size != len(arrays["targets"]):
                    raise ValueError(data)
            yield path.stem, meta["kind"], "frame", size, digest(data)
    else:
        raise ValueError(solver)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=("reduced", "maximal"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    rows = [["name", "kind", "unit", "count", "npz_sha256"]]
    rows.extend([str(value) for value in row] for row in sources(args.solver, args.folder))
    if len(rows) == 1:
        raise ValueError("Empty private bank")
    if args.export:
        with args.export.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
    else:
        with Path(__file__).with_name(f"{args.solver}.csv").open(newline="") as stream:
            if list(csv.reader(stream)) != rows:
                raise ValueError(f"Unexpected {args.solver} asset inventory")


if __name__ == "__main__":
    main()
