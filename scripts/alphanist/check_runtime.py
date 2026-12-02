"""Reject different policy, neural weights or physics source before comparing success rates."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import mujoco
import mujoco_warp
import newton
import torch
import warp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--isaaclab", type=Path, required=True)
args = parser.parse_args()
revision = subprocess.check_output(["git", "-C", str(args.isaaclab), "rev-parse", "HEAD"], text=True).strip()
if revision != "1dc8a6c39e4196a978710e0e49cde832194ccd1b":
    raise RuntimeError(f"Use the pinned public Isaac Lab replay branch; found {revision}")
study = Path(__file__).resolve().parent
policy = args.isaaclab / "source/isaaclab_tasks/isaaclab_tasks/contrib/nist/checkpoints/model_27000.pt"
neural = study.parents[1] / "newton_neural/_src/neio/weights/neio_rigid.pt"
files = {
    Path(newton.__file__).parent / "_src/solvers/mujoco/solver_mujoco.py": (
        "55e21836043dd451328dd70466a5eb18ba689e2878745bd8eedf98c637bc4a3c"
    ),
    Path(mujoco_warp.__file__).parent / "_src/solver.py": (
        "acd9b0e2ebb435b20f31f09ef53a56cc27984a3e2ee4c73a493788c199ab897d"
    ),
    Path(warp.__file__).parent / "_src/context.py": (
        "22641ad0b95746a72a68c06d583d311efb63a048e9e1f4e22311389b24b17a66"
    ),
    policy: "cd6247e867f2f09fc372e43af44939e5355fcc7b6ad0458c9b507cf65b1e5e64",
    study / "runtime/legacy.pt": "cdb676341f94e5b4869535ad85fe47a621da7bd8a1bf41a83bb08d159567e427",
    neural: "018be4fd973a8fe57c990892014ab0604c9c2103ab4985dfccfd5947af4d7884",
}
for path, expected in files.items():
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Reproduction input mismatch: {path}; expected {expected}, got {actual}")
versions = {module.__name__: module.__version__ for module in (newton, mujoco_warp, mujoco, warp, torch)}
expected_versions = {
    "newton": "1.9.0.dev0",
    "mujoco_warp": "4.0.1",
    "mujoco": "4.0.2",
    "warp": "1.17.0",
    "torch": "2.11.0+cu130",
}
if versions != expected_versions:
    raise RuntimeError(f"Reproduction runtime differs: expected {expected_versions}, got {versions}")
print(json.dumps({"verified_inputs": len(files), "versions": versions}, indent=2))
