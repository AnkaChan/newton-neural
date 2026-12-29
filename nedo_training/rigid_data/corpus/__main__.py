# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Build or extend an external rigid bank using task and seed ranges."""

import argparse
from pathlib import Path

from .bank import generate
from .interaction import FAMILIES
from .scenes import BUILDERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=[*BUILDERS, *FAMILIES], default=list(BUILDERS))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=20, help="Layouts per task")
    parser.add_argument("--pi", type=Path, help="External PI-1000 cache")
    args = parser.parse_args()
    if set(args.tasks).intersection(FAMILIES) and not args.pi:
        parser.error("PI import needs --pi")
    for name in args.tasks:
        generate(args.root, name, args.start, args.count, args.pi)
        print(name, args.start, args.start + args.count, flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
