"""Run the learned cloth solver on one prescribed body sequence."""

import argparse
from pathlib import Path

from leco._src.config import load_config
from leco._src.inference import infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequence", required=True, help="Dataset filename or absolute path")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--steps", type=int, help="Number of physical steps (default: remaining sequence)")
    parser.add_argument("--output", type=Path, default=Path("runs/infer.npz"))
    parser.add_argument("--self-contact-dat", action=argparse.BooleanOptionalAction, default=True,
                        help="Truncate deformable self-contact proposals (default on).")
    parser.add_argument("--predictor-attempts", type=int, choices=range(1, 9), help="Incremental DAT budget trials")
    args = parser.parse_args()
    infer(load_config(args.config), args.checkpoint, args.sequence, args.output,
          start_frame=args.start_frame, steps=args.steps, self_contact_dat=args.self_contact_dat,
          predictor_attempts=args.predictor_attempts)


if __name__ == "__main__":
    main()
