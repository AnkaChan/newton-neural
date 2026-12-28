# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Mix common rigid windows with a trainer's existing sources at batch boundaries."""

from collections import defaultdict
from dataclasses import dataclass
from random import Random

from .core import Window


@dataclass(frozen=True)
class Batch:
    """A homogeneous core batch or a request for one private batch from the named trainer."""

    solver: str
    source: str
    windows: tuple[Window, ...] = ()


def training_epoch(windows, *, solver, batch_size, seed, include_flagged, private_batches):
    """Visit each selected core window once and interleave explicit counts of solver-specific batches.

    Counts measure batches, not examples or loss weights. The last batch of a topology can be smaller.
    Supply providers as solver/name so the other solver's samples cannot enter by accident.
    """
    if solver not in ("reduced", "maximal") or batch_size < 1:
        raise ValueError((solver, batch_size))
    groups = defaultdict(list)
    for window in windows:
        if window.split == "train" and (include_flagged or not window.flags):
            groups[window.group].append(window)
    if not groups:
        raise ValueError("No core training windows")
    rng = Random(seed)
    batches = []
    # Keep each topology together so the reader can reuse its resident solver.
    order = sorted(groups)
    rng.shuffle(order)
    for group in order:
        block = groups[group]
        rng.shuffle(block)
        for i in range(0, len(block), batch_size):
            batches.append(Batch(solver, "core", tuple(block[i : i + batch_size])))
    # Changing a private mix must not change the order of the shared windows.
    extras = []
    for name, count in sorted(private_batches.items()):
        if not name.startswith(solver + "/") or not name.split("/", 1)[1] or not isinstance(count, int) or count < 0:
            raise ValueError((name, count))
        extras.extend([Batch(solver, name)] * count)
    rng.shuffle(extras)
    private_slots = set(rng.sample(range(len(batches) + len(extras)), len(extras)))
    core, private = iter(batches), iter(extras)
    return [next(private if i in private_slots else core) for i in range(len(batches) + len(extras))]


def load_epoch(plan, *, solver, core, private):
    """Use one solver's loaders only. A private loader retains its native reset and rollout semantics."""
    for batch in plan:
        if batch.solver != solver:
            raise ValueError(f"{batch.solver} batch sent to {solver}")
        if batch.source == "core":
            yield batch, core(batch.windows)
        else:
            yield batch, private[batch.source]()
