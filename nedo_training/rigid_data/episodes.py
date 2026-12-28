# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Draw independent warm-up and learning periods for live NeDO scenes in simulation seconds."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

DEFAULT_RANGES = Path(__file__).with_name("scene_timing.csv")


@dataclass(frozen=True)
class SceneTiming:
    """One range pair per scene. Cold starts skip pre-roll without changing the training draw."""

    pre_min_s: float
    pre_max_s: float
    sim_min_s: float
    sim_max_s: float
    cold_fraction: float

    def __post_init__(self):
        if not (
            0 <= self.pre_min_s <= self.pre_max_s < math.inf
            and 0 < self.sim_min_s < self.sim_max_s < math.inf
            and 0 <= self.cold_fraction <= 1
        ):
            raise ValueError(f"Invalid scene timing {self}")

    def sample(self, rng, dt: float) -> tuple[int, int]:
        """Return full physics steps per phase, rounded up separately at the world's actual dt."""
        if not 0 < dt < math.inf:
            raise ValueError(f"Invalid physics timestep {dt}")
        cold = rng.random() < self.cold_fraction
        pre = rng.uniform(self.pre_min_s, self.pre_max_s)
        # Sample across time scales so short training episodes remain common.
        sim = math.exp(rng.uniform(math.log(self.sim_min_s), math.log(self.sim_max_s)))
        return 0 if cold else math.ceil(pre / dt), math.ceil(sim / dt)


def read_timings(path=DEFAULT_RANGES) -> dict[str, SceneTiming]:
    """Read an explicit recipe. Reject duplicates rather than silently overriding a scene."""
    result = {}
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            name = row.pop("scene")
            if not name or name.strip() != name:
                raise ValueError(f"Invalid scene name {name!r}")
            if name in result:
                raise ValueError(f"Duplicate scene {name}")
            result[name] = SceneTiming(**{k: float(v) for k, v in row.items()})
    if not result:
        raise ValueError("Empty scene timing recipe")
    return result
