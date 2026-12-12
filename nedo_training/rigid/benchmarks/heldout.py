"""Score matched weights on fresh damped chains, joints and contacting boxes (CPU)."""
import argparse
import json
from pathlib import Path

import torch

from leco._src.nn.network import LearnedOptimizer
from leco._src.rigid.cpu import enable_cpu_network
from leco._src.rigid.scenes import HELD_OUT_JOINTS, TRAIN_JOINTS, Pool


@torch.no_grad()
def score(net, seed):
    pool = Pool(net.eval(), device="cpu", worlds=32, seed=seed, damping=.85, drives=.5,
                dt_range=(.001, .020), world_root=.25, floating=.2, pulse_worlds=4,
                joints=TRAIN_JOINTS + HELD_OUT_JOINTS, k_lin=(30, 6e7), k_ang=(30, 6e6),
                k_contact=(300, 3e8))
    sim = pool.sim
    gains, invalid = [], 0
    contacts = 0
    for _ in range(4):
        pool.reset(range(32), (1,))
        # Include loaded contacts in every draw. Each pulse world has one box.
        sim.x[:4, 2] = .02
        sim.prepare(pose_guess="full")
        contacts += len(sim.context.contacts.world)
        for k in range(5):
            after, ok = sim.iterate()
            if k == 0:
                before = sim.before
                valid = ok.clone()
            valid &= ok
            sim.accept(ok)
        invalid += int((~valid).sum())
        gains.append(((before - after) / (before.abs() + .001))[valid])
    gains = torch.cat(gains)
    return dict(seed=seed, worlds=128, iterations=5, invalid=invalid, contacts=contacts,
                mean_relative_decrease=float(gains.mean()), median_relative_decrease=float(gains.median()),
                improved_fraction=float((gains > 0).float().mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    enable_cpu_network()
    results = {}
    for path in args.checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        torch.manual_seed(394327)
        net = LearnedOptimizer(**saved["config"])
        if not results:
            results["initial"] = score(net, 926813)
        net.load_state_dict(saved["network"])
        results[str(path)] = score(net, 926813)
    args.output.write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    main()
