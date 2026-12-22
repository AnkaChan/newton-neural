# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Plan world batches before building simulator state. Planning needs only the Python standard library."""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path


def _number(name, value, *, minimum=1, integer=True):
    if integer:
        valid = type(value) is int
    else:
        valid = type(value) in (int, float) and math.isfinite(value)
    if not valid or value < minimum:
        raise ValueError(f"Invalid {name}: {value!r}")


@dataclass(frozen=True)
class GPU:
    """The limit includes model, optimizer and other fixed allocations in base_mib."""

    limit_mib: int
    base_mib: int
    speed: float = 1.0

    def __post_init__(self):
        _number("limit_mib", self.limit_mib)
        _number("base_mib", self.base_mib, minimum=0)
        _number("speed", self.speed, minimum=0, integer=False)
        if not self.speed or self.limit_mib <= self.base_mib:
            raise ValueError("Each GPU needs positive speed and usable memory")


@dataclass(frozen=True)
class Group:
    """One indivisible mix of trainer-specific counts, with cost per copy."""

    items: dict[str, int]
    copies: int
    memory_mib: int
    compute_ms: float

    def __post_init__(self):
        _number("copies", self.copies)
        _number("memory_mib", self.memory_mib)
        _number("compute_ms", self.compute_ms, minimum=0, integer=False)
        if not self.compute_ms or not isinstance(self.items, dict) or not self.items:
            raise ValueError("Each group needs items and positive compute_ms")
        for key, count in self.items.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Expected a non-empty item name")
            _number(key, count)


@dataclass
class Assignment:
    rank: int
    limit_mib: int
    base_mib: int
    estimated_mib: int
    compute_ms: float = 0.0
    items: dict[str, int] = field(default_factory=dict)


def _pack(gpus, groups):
    ranks = [Assignment(i, g.limit_mib, g.base_mib, g.base_mib) for i, g in enumerate(gpus)]
    for group in groups:

        def score(r, group=group):
            end = r.compute_ms + group.compute_ms / gpus[r.rank].speed
            free = r.limit_mib - r.estimated_mib
            return (bool(r.items), end, -free, r.rank)

        for _ in range(group.copies):
            fits = [r for r in ranks if r.estimated_mib + group.memory_mib <= r.limit_mib]
            if not fits:
                return None
            target = min(fits, key=score)
            target.estimated_mib += group.memory_mib
            target.compute_ms += group.compute_ms / gpus[target.rank].speed
            for name, count in group.items.items():
                target.items[name] = target.items.get(name, 0) + count
    return ranks


def plan(gpus: list[GPU], groups: list[Group]) -> list[Assignment]:
    """Place expensive copies first. Retry memory-first if the first packing gets stuck."""
    if not gpus or sum(g.copies for g in groups) < len(gpus):
        raise ValueError("Need at least one group copy per GPU")
    for order in (lambda g: (g.compute_ms, g.memory_mib), lambda g: (g.memory_mib, g.compute_ms)):
        ranks = _pack(gpus, sorted(groups, key=order, reverse=True))
        if ranks is not None:
            return ranks
    raise ValueError("No placement found within memory budgets. Reduce copies or change the groups.")


def load_plan(path, workers=None) -> list[Assignment]:
    """Every worker reads the same file and computes the same ordered assignments."""
    spec = json.loads(Path(path).read_text())
    if set(spec) != {"gpus", "groups"}:
        raise ValueError("Expected gpus and groups")
    if workers is not None and len(spec["gpus"]) != workers:
        raise ValueError(f"Plan must describe exactly {workers} GPU ranks")
    return plan([GPU(**g) for g in spec["gpus"]], [Group(**g) for g in spec["groups"]])
