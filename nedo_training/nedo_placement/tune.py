# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run short training trials and save the fastest measured batch within a GPU budget."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from . import load_plan

# Each unit preserves the mix of the corresponding example.
RECIPES = {
    "maximal": ({"recipe": 1}, "--stop-after", 50),
    "deformable": ({"slots": 2, "samples": 1}, "--steps", 50),
    "reduced": ({"policy": 4, "synthetic": 4}, "--train-updates", 285),
}


def measure(folder, ranks, warmup):
    times, initial, peak = [], 0, 0
    for rank in range(ranks):
        path = folder / f"rank-{rank}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        timed = [r for r in rows if r["previous"] >= warmup]
        if not timed:
            raise RuntimeError(f"No post-warmup samples in {path}. Check the trainer version.")
        elapsed = sum((r["step"] - r["previous"]) * r["ms_per_step"] for r in timed)
        times.append(elapsed / (timed[-1]["step"] - timed[0]["previous"]))
        initial = max(initial, math.ceil(rows[0]["initial_mib"]))
        peak = max(peak, math.ceil(rows[-1]["peak_sampled_mib"]))
    return times, initial, peak


def tune(args, command):
    items, stop, steps = RECIPES[args.trainer]
    root = args.out.resolve()
    root.mkdir(parents=True)  # Keep previous runs intact.
    base, memory, best = 0, 1, 0
    target = root / "world-plan.json"
    for n in sorted(set(args.per_gpu)):
        if base + memory * n > args.limit_mib:
            print(f"Stopping before {n} units per GPU. Projected memory exceeds the budget.")  # noqa: T201
            break
        folder = root / str(n)
        folder.mkdir()
        plan = {
            "gpus": [{"limit_mib": args.limit_mib, "base_mib": base}] * args.gpus,
            "groups": [{"items": items, "copies": n * args.gpus, "memory_mib": memory, "compute_ms": 1}],
        }
        trial = folder / "plan.json"
        trial.write_text(json.dumps(plan, indent=2))
        load_plan(trial, args.gpus)
        cmd = [s.replace("{output}", str(folder / "run")) for s in command]
        cmd.extend(["--world-plan", str(trial), stop, str(steps)])
        log = folder / "train.log"
        print(f"Testing {n} units per GPU. Log in {log}", flush=True)  # noqa: T201
        with log.open("w") as stream:
            result = subprocess.run(
                cmd,
                check=False,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "NEDO_TRIAL_DIR": str(folder),
                    "NEDO_PROFILE_PLACEMENT": "0",
                    "NEIO_RANKS": str(args.gpus),
                },
            )
        if result.returncode:
            error = log.read_text(errors="replace").lower()
            if "out of memory" in error or ("runtimeerror: rank " in error and "mib, limit " in error):
                print(f"Memory limit reached at {n} units per GPU.")  # noqa: T201
                break
            raise RuntimeError(f"Trial failed. See {log}")
        times, base, peak = measure(folder, args.gpus, warmup=1 if args.trainer == "reduced" else 10)
        if peak > args.limit_mib:
            break
        memory = max(1, math.ceil((peak - base) / n))
        speed = n * args.gpus * 1000 / max(times)
        row = {"per_gpu": n, "ms_per_step": times, "peak_mib": peak, "units_per_second": speed}
        print(json.dumps(row), flush=True)  # noqa: T201
        with (root / "results.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
        if speed > best:
            # Store a complete measured batch per rank. This avoids rounding the per-unit memory up n times.
            base = min(base, peak - 1)
            plan["gpus"] = [{"limit_mib": args.limit_mib, "base_mib": base}] * args.gpus
            plan["groups"] = [
                {
                    "items": {k: v * n for k, v in items.items()},
                    "copies": args.gpus,
                    "memory_mib": max(1, peak - base),
                    "compute_ms": max(times),
                }
            ]
            target.write_text(json.dumps(plan, indent=2) + "\n")
            load_plan(target, args.gpus)
            best = speed
    if not best:
        raise RuntimeError("No measured batch fits the GPU budget")
    print(f"Selected {target}")  # noqa: T201


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Append -- and the training command with {output}.")
    parser.add_argument("trainer", choices=RECIPES)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--limit-mib", type=int, required=True)
    parser.add_argument("--per-gpu", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--out", type=Path, default=Path("profile"))
    split = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    args = parser.parse_args(sys.argv[1:split])
    command = sys.argv[split + 1 :]
    if min(args.gpus, args.limit_mib, *args.per_gpu) < 1:
        parser.error("Counts and memory budget must be positive")
    if not command or not any("{output}" in part for part in command):
        parser.error("Put {output} in the command to isolate trial outputs")
    reserved = {"--resume", "--world-plan", "--stop-after", "--steps", "--train-updates"}
    if any(part.split("=")[0] in reserved for part in command):
        parser.error("The tuner starts fresh trials and supplies the plan and step count")
    tune(args, command)


if __name__ == "__main__":
    main()
