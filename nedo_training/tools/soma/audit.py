"""Audit every v3 garment and motion combination plus fresh procedural starts, without training."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from leco._src.config import load_config
from leco._src.nn.network import LearnedOptimizer
from leco._src.training.pool import EpisodePool
from leco._src.training.quality import UnsafeStart, collapsed


class AuditPool(EpisodePool):
    def _prepare(self, episode):
        # No optimizer iterations. build_episode has already screened current contacts.
        pass


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--units", type=int, default=1000)
    parser.add_argument("--only-units", action="store_true")
    parser.add_argument("--max-dt", action="store_true", help="Probe all garment starts at the longest timestep")
    parser.add_argument("--seed", type=int, default=4243)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if not cfg.data.soma_root:
        raise ValueError("Expected the SOMA v3 recipe")
    torch.manual_seed(args.seed)
    net = LearnedOptimizer(**asdict(cfg.network)).cuda()
    gen = torch.Generator().manual_seed(args.seed)
    pool = AuditPool(cfg, net, "cuda", gen)
    garments = pool.dataset.garments
    designs = garments.designs.copy()
    lo, hi = cfg.train.timestep_range
    with args.out.open("x") as out:

        def audit(dataset, dt, index=None):
            retries = []
            for _ in range(32):
                if index is not None:
                    dataset.queue = [index]
                try:
                    sequence = dataset.sample(gen, steps=128, dt=dt)
                    ep = pool._sample_episode(sequence, False, None)
                except UnsafeStart as error:
                    retries.append(str(error))
                    continue
                seq = ep.sequence
                model = ep.solver.model
                if collapsed(model, seq, ep.state.positions[None]).item():
                    raise RuntimeError(f"Collapsed start {seq.name}")
                row = {
                    "name": seq.name,
                    "dt": dt,
                    "retries": retries,
                    "material": asdict(model.material),
                    "meta": seq.metadata,
                    "max_first_motion": float((seq.body_frames[1] - seq.body_frames[0]).norm(dim=-1).max()),
                }
                out.write(json.dumps(row, allow_nan=False) + "\n")
                return
            raise RuntimeError(f"No safe draw for {index}: {retries}")

        for i, clip in enumerate([] if args.only_units else garments.clips):
            for j, design in enumerate(designs[clip["body"]]):
                garments.designs[clip["body"]] = [design]
                audit(garments, hi if args.max_dt else (lo, hi)[(i + j) % 2], i)
            if i % 20 == 0:
                out.flush()
                print("motion", i, flush=True)  # noqa: T201
        for i in range(args.units):
            audit(pool.dataset.unit_tests, lo + (hi - lo) * float(torch.rand((), generator=gen)))
            if i % 50 == 0:
                out.flush()
                print("unit", i, flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
