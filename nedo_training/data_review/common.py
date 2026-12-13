"""Shared paths and helpers of the training-data review.

The review measures what the shipped deformable weight trained on. The recipe is
``configs/local_iso_500k.yaml``. Nothing here names a folder of one machine:

- The data sets are where the config says, or under ``NEDO_DATASETS`` if that
  environment variable is set (see ``leco._src.config.load_config``).
- The shipped weight is the one packaged in this repository.
- ``NEDO_RUN`` (optional) is the folder of the training run of that weight
  (``weights_500000.pt``, ``train.jsonl``). Only ``measure_assets.py`` reads it,
  to compare the run with the packaged weight.
- ``NEDO_EXAMPLE_CONFIGS`` (optional) is a folder with the configs of the five
  benchmark sequences. Only ``aggregate.py`` reads it.
"""

import json
import os
from pathlib import Path

REVIEW = Path(__file__).resolve().parent
TRAINING = REVIEW.parent
SITE = REVIEW / "site"
DATA = SITE / "data"
IMG = SITE / "img"
CONFIG = TRAINING / "configs" / "local_iso_500k.yaml"
# The weight that newton-neural ships: the same tensors as step 500000 of the run ``local_iso_500k``.
SHIPPED_WEIGHT = TRAINING.parent / "newton_neural" / "_src" / "nedo" / "weights" / "nedo_deformable.pt"
RUN = Path(os.environ["NEDO_RUN"]) if os.environ.get("NEDO_RUN") else None
EXAMPLE_CONFIGS = Path(os.environ["NEDO_EXAMPLE_CONFIGS"]) if os.environ.get("NEDO_EXAMPLE_CONFIGS") else None


def _datasets():
    """The folder of the data sets: ``NEDO_DATASETS``, or the folder that the recipe names."""
    if os.environ.get("NEDO_DATASETS"):
        return Path(os.environ["NEDO_DATASETS"])
    from leco._src.config import load_config

    return Path(load_config(CONFIG).data.hood_root).parent


DATASETS = _datasets()


def load_training_config(path=CONFIG):
    """The training config, twice (kept for the callers that took an adjusted and an original copy)."""
    from leco._src.config import load_config

    config = load_config(path)
    return config, config


def network_state(path=SHIPPED_WEIGHT):
    """The network tensors of a weight file: a training weight (``network``) or a packaged weight (``state``)."""
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=False)
    return saved["network"] if "network" in saved else saved["state"]


def write_json(name, payload):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / name
    path.write_text(json.dumps(payload, indent=1, allow_nan=False))
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    return path


def summary(values, percentiles=(0, 1, 5, 25, 50, 75, 95, 99, 100)):
    """Percentiles and the mean of a 1-D array, as plain floats."""
    import numpy as np

    values = np.asarray(values, dtype=np.float64).ravel()
    if not values.size:
        return {"count": 0}
    result = {f"p{p}": float(np.percentile(values, p)) for p in percentiles}
    result.update(count=int(values.size), mean=float(values.mean()))
    return result


def histogram(values, bins, *, log=False, range=None):
    """Counts and edges of a histogram, as plain lists."""
    import numpy as np

    values = np.asarray(values, dtype=np.float64).ravel()
    if log:
        values = values[values > 0]
        low, high = range if range is not None else (values.min(), values.max())
        edges = np.logspace(np.log10(low), np.log10(high), bins + 1)
    else:
        low, high = range if range is not None else (values.min(), values.max())
        edges = np.linspace(low, high, bins + 1)
    counts, _ = np.histogram(values, edges)
    return {"edges": edges.tolist(), "counts": counts.tolist(), "log": log,
            "below": int((values < edges[0]).sum()), "above": int((values > edges[-1]).sum())}
