# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the Onyx simulations and controls with this checkout's NeDO solver."""

import argparse
import inspect
import os
import subprocess
import sys
from pathlib import Path

from newton_neural.nedo import SolverNeDO

HERE = Path(__file__).resolve().parent


def run(script, *args, **settings):
    """Run each scene in its own process so it releases GPU memory on exit."""
    subprocess.run([sys.executable, HERE / script, *args], env={**os.environ, **settings}, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the simulation caches and measurements")
    parser.add_argument("--check-only", action="store_true", help="Repeat the checks on existing caches")
    args = parser.parse_args()
    solver = Path(inspect.getfile(SolverNeDO)).resolve()
    if not solver.is_relative_to(HERE.parents[1]):
        raise RuntimeError(
            f"SolverNeDO loaded from {solver}. Unset PYTHONPATH and run uv sync --frozen in this checkout."
        )
    print(f"SolverNeDO loaded from {solver}", flush=True)

    root = args.output.resolve()
    if not args.check_only:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            parser.error("Use an empty output directory or pass --check-only.")
        run("scrub_lid.py", root / "lid.npz")
        run("scrub_lid.py", root / "no_lid_contact.npz", "--no-contact")
        run("scrub.py", root / "sim.npz", MU="0.86", SECONDS_SIM="16")
        run("scrub.py", root / "free.npz", MU="0", SECONDS_SIM="6.55")

    run("scrub_contact_check.py")
    run("scrub_film.py", root)
    print(f"Measurements saved to {root / 'audit.json'}")


if __name__ == "__main__":
    main()
