"""Measure the start transient of the recorded episodes: stretch and speed against the step index.

Reads the rollouts of ``capture_animations.py`` (``raw/anim``) and writes ``site/data/transient.json``.
The stretch measure is an edge-strain sum, ``sum((ratio - 1)^2 * rest length)`` over the edges,
relative to its value in the start state. It is a proxy of the membrane energy, not the energy itself.
"""

import json

import numpy as np

from common import REVIEW, write_json

STEPS = (0, 1, 2, 3, 4, 8, 16, 32, 64, 128)
MIN_HORIZON = 32


def main():
    index = json.loads((REVIEW / "raw" / "anim" / "index.json").read_text())
    rows = {j: {"strain": [], "cloth_speed": [], "body_speed": []} for j in STEPS}
    episodes = 0
    for key, meta in index["episodes"].items():
        if meta["horizon"] < MIN_HORIZON:
            continue
        episodes += 1
        with np.load(REVIEW / "raw" / "anim" / f"episode_{key}.npz") as data:
            cloth, body, edges, rest = data["cloth"], data["body"], data["edges"], data["rest_edge_length"]

        def strain(x):
            ratio = np.linalg.norm(x[edges[:, 1]] - x[edges[:, 0]], axis=-1) / rest
            return float(((ratio - 1) ** 2 * rest).sum())

        start = strain(cloth[0])
        for j in STEPS:
            if j >= len(cloth):
                continue
            rows[j]["strain"].append(strain(cloth[j]) / start)
            if j:
                rows[j]["cloth_speed"].append(float(np.sqrt(((cloth[j] - cloth[j - 1]) ** 2).sum(-1).mean()) / meta["dt"]))
                rows[j]["body_speed"].append(float(np.sqrt(((body[j] - body[j - 1]) ** 2).sum(-1).mean()) / meta["dt"]))
    table = []
    for j in STEPS:
        strain_values = np.asarray(rows[j]["strain"])
        low, median, high = np.percentile(strain_values, (25, 50, 75))
        entry = {"step": j, "episodes": int(len(strain_values)), "strain_p25": float(low), "strain_p50": float(median),
                 "strain_p75": float(high)}
        if j:
            entry.update(cloth_speed_p50=float(np.median(rows[j]["cloth_speed"])),
                         body_speed_p50=float(np.median(rows[j]["body_speed"])))
        table.append(entry)
    write_json("transient.json", {"episodes": episodes, "min_horizon": MIN_HORIZON, "rows": table})


if __name__ == "__main__":
    main()
