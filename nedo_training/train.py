"""Train LeCO with gradients of the physical objective."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from leco._src.config import load_config
from leco._src.training.runner import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--output", type=Path, default=Path("runs/train"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, help="Override the total optimizer updates for a smoke run")
    args = parser.parse_args()
    train(load_config(args.config), args.output, resume=args.resume, steps=args.steps)


if __name__ == "__main__":
    main()
