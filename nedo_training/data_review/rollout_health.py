"""Screen fixed v2 rollouts without changing episode scheduling or rewriting archives."""

import json
import math
import sys
from pathlib import Path


def screen(record):
    """Distinguish reaching the horizon from passing the 5x stretch screen."""
    end = record.get("legacy_end", record["end"])
    if end != "completed":
        return end
    steps = record["steps"]
    if not steps or len(steps) != record["horizon"] or len(steps) != record["steps_done"]:
        return "incomplete"
    for step in steps:
        if step.get("ratio_max") is None or any(isinstance(v, float) and not math.isfinite(v) for v in step.values()):
            return "invalid_metrics"
    return "overstretch" if any(step["ratio_max"] > 5 for step in steps) else "completed"


def summarize(records):
    """Read both historical and screened indices."""
    records = list(records)
    return {
        "episodes": len(records),
        "intersection_samples": sum("self_intersections" in s for e in records for s in e["steps"]),
        **{
            f"{kind}_hit_samples": sum(s.get(f"{kind}_intersections", 0) > 0 for e in records for s in e["steps"])
            for kind in ("self", "body")
        },
        "legacy_completed": sum(e.get("legacy_end", e["end"]) == "completed" for e in records),
        "completed": sum(screen(e) == "completed" for e in records),
        **{
            label: max(
                (s[key] for e in records for s in e["steps"] if s.get(key) is not None and math.isfinite(s[key])),
                default=None,
            )
            for key, label in (
                ("self_intersections", "peak_self_pairs"),
                ("body_intersections", "peak_body_pairs"),
                ("ratio_max", "worst_stretch"),
                ("ratio_p99", "worst_p99_stretch"),
                ("speed_max", "max_speed"),
                ("pin_error_max", "max_pin_error"),
            )
        },
    }


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, json.dumps(summarize(json.loads(Path(path).read_text())["episodes"].values())))  # noqa: T201
