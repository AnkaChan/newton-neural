"""Train LeCO with gradients of the physical objective."""

# Bind one GPU before importing torch or any simulation modules.
# ruff: noqa: PLC0415

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs" / "deformable_v3.yaml")
    parser.add_argument("--output", type=Path, default=Path("runs/train"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, help="Override the total optimizer updates for a smoke run")
    parser.add_argument("--world-plan", type=Path, help="Global placement JSON. Use torchrun for multiple GPUs.")
    args = parser.parse_args()
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    if workers > 1:
        if not args.world_plan:
            parser.error("Multi-GPU training requires --world-plan")
        local = int(os.environ["LOCAL_RANK"])
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not visible or "," in visible:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[local] if visible else str(local)

    from leco._src.config import load_config
    from leco._src.training.runner import train

    config = load_config(args.config)
    if not args.resume and config.data.soma_root is None and config.data.unit_test_probability < 1:
        parser.error("New garment training uses SOMA v3. Use configs/deformable_v3.yaml or resume a legacy run.")
    if not args.world_plan:
        return train(config, args.output, resume=args.resume, steps=args.steps)

    import torch
    import torch.distributed as dist
    from leco._src.training.placement import Placement

    placement = Placement(args.world_plan, config)
    folder = f"rank-{placement.rank}"
    if workers > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda:0"))
    try:
        resume = args.resume / folder / "checkpoint.pt" if args.resume else None
        train(placement.config, args.output / folder, resume=resume, steps=args.steps, placement=placement)
    finally:
        if workers > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
