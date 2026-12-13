"""Compare weights on the same scenes: residual of the implicit Euler step and the share of finished episodes.

Reads ``raw/v2/<set>__<weight>/index.json`` of ``rollout_v2.py`` (sets ``old``, ``body``, ``unit``) and writes
``site/data/v2_weights.json``. Every weight sees the same scenes: the first N drawn from one seed. The script
checks that.
"""

import json

import numpy as np

from common import REVIEW, write_json

RAW = REVIEW / "raw" / "v2"
WEIGHTS = [("shipped", "Shipped (local_iso_500k)", "500k steps, history 1, RMS-normalised gradient"),
           ("h3_base", "grad_h3_base", "1M steps, history 3, RMS-normalised gradient"),
           ("h3_logmag", "grad_h3_logmag", "as base, plus log10 of the gradient RMS as an input"),
           ("h3_asinh", "grad_h3_asinh", "as base, but asinh-compressed gradient in place of RMS division")]
CATEGORIES = [("old", None, "Current data (old recipe)"), ("body", None, "v2: cloth on body"),
              ("unit", "drop", "v2: drop, stack, slide"), ("unit", "clamp", "v2: clamp"),
              ("unit", "push", "v2: push"), ("unit", "solid", "v2: solids")]


def per_episode(episode, key):
    return float(np.median([s[key] for s in episode["steps"]])) if episode["steps"] else float("nan")


def main():
    runs = {}
    for name in ("old", "body", "unit"):
        for weight, _, _ in WEIGHTS:
            path = RAW / f"{name}__{weight}" / "index.json"
            if path.exists():
                runs[name, weight] = json.loads(path.read_text())["episodes"]
    weights = [w for w in WEIGHTS if all((name, w[0]) in runs for name in ("old", "body", "unit"))]
    rows, same = [], True
    for name, family, label in CATEGORIES:
        first = runs[name, weights[0][0]]
        ids = [k for k, e in first.items() if family is None or e["scene"].get("family") == family]
        for weight, _, _ in weights[1:]:                                   # the same scene under the same number
            other = runs[name, weight]
            same &= all(k in other and other[k]["name"] == first[k]["name"] and other[k]["vertices"] == first[k]["vertices"]
                        for k in ids)
        # The paired set: the scenes that every weight finished. The residual is compared on it.
        paired = [k for k in ids if all(runs[name, w[0]][k]["end"] == "completed" for w in weights)]
        row = {"label": label, "episodes": len(ids), "paired": len(paired), "weights": {}}
        for weight, _, _ in weights:
            episodes = runs[name, weight]
            row["weights"][weight] = {
                "finished": sum(episodes[k]["end"] == "completed" for k in ids) / max(len(ids), 1),
                "relative": float(np.median([per_episode(episodes[k], "relative_p50") for k in paired])) if paired else None,
                "relative95": float(np.median([per_episode(episodes[k], "relative_p95") for k in paired])) if paired else None,
                # Mean over the paired episodes of log10(residual / residual of the first weight).
                "log_ratio": float(np.mean([np.log10(per_episode(episodes[k], "relative_p50")
                                                     / per_episode(first[k], "relative_p50")) for k in paired])) if paired else None,
                "wins": sum(per_episode(episodes[k], "relative_p50") < per_episode(first[k], "relative_p50") for k in paired),
            }
        rows.append(row)
        print(label, len(ids), "paired", len(paired),
              {w: (round(v["finished"], 2), None if v["relative"] is None else round(v["relative"], 4)) for w, v in row["weights"].items()})
    print("same scenes for every weight:", same)
    write_json("v2_weights.json", {"weights": [{"key": k, "label": l, "note": n} for k, l, n in weights],
                                   "rows": rows, "same_scenes": bool(same)})


if __name__ == "__main__":
    main()
