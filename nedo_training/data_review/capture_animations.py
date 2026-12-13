"""Record full rollouts of the training loop for the animations of the site.

Same loop as ``measure_replay.py`` (same seed, frozen weight of step 500000, no optimizer
step), but this script keeps the cloth and body vertices of every physical step for two
sets of episodes:

* ``pool``: every episode of each of the 12 pool slots until the slot has ``--pool-frames``
  states. This is the stream of episodes as the training sees it, short episodes included.
* ``garment``: for each garment template, the longest episode that ran to its horizon.

Output: ``raw/anim/episode_<id>.npz`` and ``raw/anim/index.json``.

Needs one visible GPU: ``CUDA_VISIBLE_DEVICES=0 python capture_animations.py``.
"""

import argparse
from dataclasses import asdict
import json
import time

import numpy as np
import torch

from common import REVIEW, load_training_config, network_state
from leco._src.config import resolve_device
from leco._src.nn.network import LearnedOptimizer
from leco._src.training.batch import TrainingBatch
from leco._src.training.pool import EpisodePool
from leco._src.training.schedule import contact_scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-iterations", type=int, default=100000)
    parser.add_argument("--pool-frames", type=int, default=300, help="states to keep for each pool slot")
    parser.add_argument("--training-step", type=int, default=500000)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    config, _ = load_training_config()
    device = resolve_device()
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    network = LearnedOptimizer(**asdict(config.network)).to(device).train()
    network.load_state_dict(network_state())
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    step0 = args.training_step
    scale = contact_scale(config, step0)
    body_k = config.physics.body_contact_stiffness * scale
    cloth_k = config.physics.cloth_contact_stiffness * scale
    longest = max(config.train.episode_horizons)

    out = REVIEW / "raw" / "anim"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("episode_*.npz"):
        old.unlink()

    count = {"episodes": 0}
    live = {}                                          # slot -> episode being recorded
    saved = {}                                         # id -> metadata of a stored episode
    slot_stream = {}                                   # slot -> [ids], in order
    slot_frames = {}                                   # slot -> states stored so far
    best = {}                                          # garment -> id of the longest completed episode
    reason = {"value": "bad_edges"}

    def cpu(tensor):
        return tensor.detach().cpu().numpy().astype(np.float32)

    def register(slot, episode):
        sequence, model = episode.sequence, episode.solver.model
        live[slot] = {
            "meta": {
                "id": count["episodes"], "slot": slot, "garment": sequence.metadata["garment"],
                "motion": sequence.metadata["motion"].rsplit("/", 1)[-1].removesuffix(".npz"),
                "start_frame": int(sequence.metadata["start_frame"]), "gender": sequence.metadata["body_gender"],
                "betas": sequence.metadata["body_betas"], "horizon": int(sequence.num_steps), "dt": float(sequence.dt),
                "iterations": int(episode.solver.config.iterations), "vertices": len(model.rest),
                "pinned": int(model.pinned.sum()), "material": asdict(model.material),
            },
            "cloth": [cpu(episode.state.positions)], "body": [cpu(episode.control.body_current)],
            "faces": sequence.faces.numpy().astype(np.int32), "body_faces": sequence.body_faces.numpy().astype(np.int32),
            "edges": model.edges.detach().cpu().numpy().astype(np.int32), "rest_edge_length": cpu(model.rest_edge_length),
            "pinned": model.pinned.detach().cpu().numpy(),
        }
        count["episodes"] += 1

    def store(item):
        meta = item["meta"]
        if meta["id"] in saved:
            return
        np.savez_compressed(out / f"episode_{meta['id']}.npz", cloth=np.stack(item["cloth"]), body=np.stack(item["body"]),
                            faces=item["faces"], body_faces=item["body_faces"], edges=item["edges"],
                            rest_edge_length=item["rest_edge_length"], pinned=item["pinned"])
        saved[meta["id"]] = meta

    def finish(slot, completed):
        item = live.pop(slot)
        meta = item["meta"]
        meta["end"] = "completed" if completed else reason["value"]
        meta["steps_done"] = len(item["cloth"]) - 1
        if slot_frames.get(slot, 0) < args.pool_frames:
            store(item)
            slot_stream.setdefault(slot, []).append(meta["id"])
            slot_frames[slot] = slot_frames.get(slot, 0) + len(item["cloth"])
        garment = meta["garment"]
        if completed and (garment not in best or meta["horizon"] > saved[best[garment]]["horizon"]):
            store(item)
            best[garment] = meta["id"]

    original_reset = EpisodePool.reset

    def reset(self, index, step):
        episode = self.episodes[index]
        if index in live:
            finish(index, episode.state.frame == episode.sequence.num_steps)
        original_reset(self, index, step)
        register(index, self.episodes[index])

    EpisodePool.reset = reset

    started = time.monotonic()
    pool = EpisodePool(config, network, device, generator, step=step0)
    for slot, episode in enumerate(pool.episodes):
        register(slot, episode)
    batch = TrainingBatch(network)

    def done():
        return (len(slot_frames) == len(pool.episodes) and min(slot_frames.values()) >= args.pool_frames
                and len(best) == len(pool.dataset.names) and all(saved[i]["horizon"] == longest for i in best.values()))

    iteration = 0
    with torch.no_grad():
        while iteration < args.max_iterations and not done():
            iteration += 1
            torch.compiler.cudagraph_mark_step_begin()
            selected = torch.randperm(len(pool.episodes), generator=generator)[:config.train.sequence_mean_samples].tolist()
            completed = batch.iterate(pool.episodes, selected, body_stiffness=body_k, cloth_stiffness=cloth_k)
            accepted = {index for index, _ in completed}
            for index, result in completed:
                episode = pool.episodes[index]
                if episode.state.iteration + 1 == episode.solver.config.iterations:
                    # The last iteration of a physical step: keep the end state and the body it met.
                    live[index]["cloth"].append(cpu(result.positions))
                    live[index]["body"].append(cpu(episode.control.body_next))
            with pool.batch_preparation():
                reason["value"] = "rejected_nonfinite"
                for index in selected:
                    if index not in accepted:
                        pool.reset(index, step0)
                reason["value"] = "bad_edges"
                pool.accept_many(completed, step0)
            if iteration % 2000 == 0:
                print(json.dumps({"iteration": iteration, "episodes": count["episodes"], "stored": len(saved),
                                  "garments": len(best),
                                  "garments_at_longest": sum(saved[i]["horizon"] == longest for i in best.values()),
                                  "seconds": round(time.monotonic() - started, 1)}), flush=True)

    keep = set(best.values()) | {i for ids in slot_stream.values() for i in ids}
    for path in out.glob("episode_*.npz"):
        if int(path.stem.split("_")[1]) not in keep:
            path.unlink()
    index = {
        "iterations": iteration, "training_step": step0, "seed": args.seed, "contact_scale": scale,
        "pool_frames": args.pool_frames, "episodes_started": count["episodes"],
        "pool": {str(slot): ids for slot, ids in sorted(slot_stream.items())},
        "garment": {garment: best[garment] for garment in sorted(best)},
        "episodes": {str(i): saved[i] for i in sorted(keep)},
    }
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(json.dumps({"event": "done", "iterations": iteration, "stored": len(keep),
                      "seconds": round(time.monotonic() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
