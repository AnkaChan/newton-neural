# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Translate shared placement counts for the external rigid trainers."""


def maximal_shard(args, assignments, rank):
    """Expand complete recipes or distribute named asset copies and chain batches."""
    if (
        args.asset_exclude
        or not args.assets
        or not args.asset_names
        or len(set(args.asset_names)) != len(args.asset_names)
    ):
        raise ValueError("Placement requires distinct named assets without exclusions")
    recipe_size = args.worlds + args.asset_worlds
    names = args.asset_names
    layouts = []
    for assignment in assignments:
        items = assignment.items
        if set(items) == {"recipe"}:
            repeats = items["recipe"]
            assets = dict.fromkeys(names, repeats)
        else:
            if "chains" not in items or not set(items) <= {"chains", *names}:
                raise ValueError("Expected recipe or chains with named assets on every rank")
            repeats = items["chains"]
            assets = {name: items[name] for name in names if name in items}
            if not assets:
                raise ValueError("Each rank needs at least one asset")
        layouts.append((repeats, assets))
    total = sum(n for n, _ in layouts)
    for name in names:
        if sum(assets.get(name, 0) for _, assets in layouts) != total:
            raise ValueError(f"Expected {total} copies of {name} across all ranks")
    repeats, assets = layouts[rank]
    for key in ("worlds", "pulse_worlds", "link_variant_worlds", "impact_worlds", "shape_worlds"):
        setattr(args, key, getattr(args, key) * repeats)
    args.asset_names = list(assets)
    args.asset_worlds = sum(assets.values())
    return recipe_size * total, assets


def reduced_layout(assignments, *, mixed_iterations):
    """Require compatible pools on all ranks and global normalization for unequal batches."""
    layouts = [r.items for r in assignments]
    if any(not {"policy"} <= counts.keys() <= {"policy", "synthetic"} for counts in layouts):
        raise ValueError("Reduced placement requires policy and optional synthetic counts")
    if len({"synthetic" in counts for counts in layouts}) != 1:
        raise ValueError("All ranks must use the same set of training pools")
    if not mixed_iterations and any(counts != layouts[0] for counts in layouts):
        raise ValueError("Unequal batches require --mixed-iterations for global active-world normalization")
    return layouts
