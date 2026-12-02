# AlphaNIST: older NeIO and PR #2 on shared physics

Replay the existing AlphaNIST policy with two frozen NeIO optimizers. This branch
starts at [newton-neural PR #2](https://github.com/newton-physics/newton-neural/pull/2),
commit `70a1b2fb2b53c05635bb32c22cd6d8ae4d7f8d23`. Nothing is trained.

The working integration uses **Newton collision detection and MuJoCo Warp
dynamics, actuation, constraints and implicitfast integration**. NeIO replaces
the acceleration constraint optimizer. This is an experiment using internal
APIs of the pinned runtime; it is not the PR's native VBD solver.

## Run both comparisons

Requirements: Linux x86-64, Git with Git LFS, `uv`, `curl`, and an NVIDIA GPU and
driver supporting CUDA 13. The local validation used an RTX 5090. Allow disk
space for the Isaac Lab environment and assets; the first run compiles kernels
and downloads public NVIDIA Factory scene assets.

```bash
git clone --branch codex/alphanist-neio-replay https://github.com/ooctipus/newton-neural.git
cd newton-neural
bash scripts/alphanist/setup.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh
```

Change `CUDA_VISIBLE_DEVICES` to select the physical GPU. Setup creates a dedicated
environment under `scripts/alphanist/runtime/IsaacLab`; it does not need GitHub
authentication. It installs this checkout without upgrading the physics packages.
Do not run `uv sync` at the newton-neural root for this experiment.

Results and console logs are written to `scripts/alphanist/results/legacy.*` and
`pr2.*`. Each JSON includes successes, completed episodes, first episodes,
per-variant results, termination counts, checkpoint hashes and runtime versions.
`run.sh` checks the policy, neural weights and physics source hashes first.

Both runs use 64 environments, seed 42, 14 seconds of simulated time per
environment, FP32 network inference, and **60 neural updates per physics
substep**. An action spans 40 ms: four 10 ms ticks, each with two 5 ms substeps.
History is cleared at each substep. Compilation and the caller's CUDA graph are
enabled. Numerical fallback is disabled; the shared physics retains its
bilateral preconditioner, warmstart, line search and best-iterate selection.

To select a different budget or run the numerical control:

```bash
lab="$PWD/scripts/alphanist/runtime/IsaacLab"
CUDA_VISIBLE_DEVICES=0 uv run --no-project --python "$lab/.venv/bin/python" python \
  scripts/alphanist/replay.py --isaaclab "$lab" --solver pr2 --iterations 30 \
  --num_envs 64 --duration-s 14 --output scripts/alphanist/results/pr2-30.json \
  presets=newton_mjwarp env.sim.physics.num_substeps=2 visualizer=none
```

Use `--solver legacy` for the older optimizer, or `--solver mjwarp` for the
numerical control, which uses **100 maximum solver iterations and 50 maximum
line-search iterations**. `--iterations` only affects neural mode.

## Measured success and interpretation

The original measurements, preserved in [measurements.json](measurements.json):

| Constraint optimizer | Budget per physics substep | Successful / completed episodes |
|---|---|---|
| Older NeIO, FP32 | 60 neural updates | 89 / 111 (80.2%) |
| PR #2 NeIO, FP32 | 60 neural updates | 68 / 96 (70.8%) |
| MuJoCo Warp | 100 solver iterations maximum; 50 line-search iterations maximum | 99 / 118 (83.9%) |

Success counts include autoresets; they are not successes divided by 64.
First-episode successes were respectively 47/64, 39/64 and 49/64. These are
single-seed, short evaluations. GPU reductions are nondeterministic, so reruns
need not reproduce the exact integer counts. Elapsed time includes compilation,
resets and diagnostics and is not a physics throughput measurement.

**This is not a checkpoint-only comparison.** The policy, task, physics and
iteration budget are shared, but the neural optimizer implementations differ:

* Older `rigid_e`, training step 270000: six step-scale outputs and gradient RMS
  over all six coordinates in each world.
* PR `a3-adaptive-gravity`, training step 520000: two step-scale outputs
  (translation/rotation), separate force/torque normalization by articulation or
  object, and normalized direction history with rotation transport.

Both have a three-iteration history, 42 input features and width 192. Their
checkpoint formats and feature conventions differ; swapping only the files is
not a valid ablation.

Fresh validation of the public setup and `run.sh` completed both full runs:
older NeIO **78/102 (76.5%)**, PR NeIO **65/92 (70.7%)**. These rerun results are
stored separately from the original measurements in `measurements.json`.

## Public source and weights

* [Isaac Lab fork](https://github.com/ooctipus/IsaacLab/tree/codex/neio-alphanist-replay),
  `1dc8a6c39e4196a978710e0e49cde832194ccd1b`: existing public
  `codex/nist-latest-20261116` task plus the exact policy and local Franka assets.
* [Newton fork](https://github.com/ooctipus/newton/tree/codex/nist-latest-20261116),
  `eadb3978d7d944598a8a7ebaaa439220bcb0ef1d`: identical source tree to the runtime
  used in the original measurements.
* [MuJoCo Warp upstream](https://github.com/google-deepmind/mujoco_warp/commit/18daa9abc88ec2b11c1676e93ab030e2defb9943),
  `18daa9abc88ec2b11c1676e93ab030e2defb9943`: the measured runtime. Setup explicitly
  overrides Isaac Lab's older locked revision `9ed5b8b9` after synchronization.
* MuJoCo Core `4.0.2.dev1023221487`, Warp `1.17.0`, Torch `2.11.0+cu130`, and
  rsl-rl `5.4.1` are supplied by the Isaac Lab lockfile.
* The unchanged older neural weights are downloaded from
  [Anka's public Newton commit](https://github.com/AnkaChan/newton/blob/2aff9356f40973bcf9742ddbcce4e864ebe31755/experiments/neio-reference/checkpoints/rigid_e/weights_270000.pt).
  The PR weights are already included in this repository.

No `*-alphaNIST` snapshot repository is used by this setup.

## Ownership and validation

`replay.py` is the composition root: it selects the task, policy and optimizer
and attaches the shared physics to Isaac Lab's solver lifecycle. `physics.py`
owns the acceleration/body coordinate map and one common solve loop. Isaac Lab
owns task resets and outer graph capture. Newton and MuJoCo Warp own physical
stages. PR neural code stays in `newton_neural`; `legacy/` contains the older
network/features/history implementation needed for the comparison. Its unused
optimizer registry, duplicate state type, generic base hooks and unused hybrid
inference kernels are removed.
Neither implementation brings in a second physics loop or a VBD solver.

All physics functions outside the constructor were checked to be AST-identical
to the measured integration. The focused tests cover the physical objective's
gradient, accepted history and rollback, absence of numerical fallback, model
changes, graph capture and selective reset for both optimizers. Structural
checks reject duplicate physics and duplicate optimizer protocol ownership.

```bash
lab="$PWD/scripts/alphanist/runtime/IsaacLab"
CUDA_VISIBLE_DEVICES=0 uv run --no-project --python "$lab/.venv/bin/python" python \
  -m unittest discover -s scripts/alphanist -p 'test_*.py' -v
```
