# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Inspect the recorded core or verify the pinned snapshot without loading a solver."""

import argparse
import json
import sys
from pathlib import Path

from .core import fingerprint, read_core, read_index, summary, write_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--export", type=Path, help="Write an index for a newly generated bank")
    parser.add_argument("--verify", action="store_true", help="Require the checked-in December 28 fingerprint")
    args = parser.parse_args()
    if (args.verify or args.export) and args.root is None:
        parser.error("--verify and --export require a data root")
    windows = read_core(args.root) if args.root else read_index()
    report = summary(windows)
    if args.export:
        write_index(windows, args.export)
    if args.verify:
        report["sha256"] = fingerprint(args.root)
        if windows != read_index() or report != json.loads(Path(__file__).with_name("dec28.json").read_text()):
            raise ValueError(f"Dataset does not match the pinned snapshot: {report}")
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
