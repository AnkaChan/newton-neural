# AlphaNIST: older NeIO and PR #2 on shared physics

Replay the existing AlphaNIST policy with two frozen NeIO optimizers. This branch
starts at [newton-neural PR #2](https://github.com/newton-physics/newton-neural/pull/2),
commit `70a1b2fb2b53c05635bb32c22cd6d8ae4d7f8d23`. Nothing is trained.

The working integration uses **Newton collision detection and MuJoCo Warp
dynamics, actuation, constraints and implicitfast integration**. NeIO replaces
the acceleration constraint optimizer. This is an experiment using internal
APIs of the pinned runtime; it is not the PR's native VBD solver.

## Run the 256-environment comparison

Requirements: Linux x86-64, Git with Git LFS, `uv`, `curl`, and an NVIDIA GPU and
driver supporting CUDA 13. The measurements use an RTX 5090. The first run
compiles kernels and downloads public NVIDIA Factory scene assets.

```bash
git clone --branch codex/alphanist-neio-replay https://github.com/ooctipus/newton-neural.git
cd newton-neural
bash scripts/alphanist/setup.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh all
```

For an existing clone, run `git pull --ff-only` first. Change
`CUDA_VISIBLE_DEVICES` to select the physical GPU. Setup creates a dedicated
environment under `scripts/alphanist/runtime/IsaacLab`; it does not need GitHub
authentication. Do not run `uv sync` at the newton-neural root for this experiment.

Each configuration can also be run individually:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh mjwarp
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh legacy 10
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh legacy 30
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh legacy 60
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh pr2 10
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh pr2 30
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh pr2 60
```

`legacy` selects older NeIO; `pr2` selects new NeIO. The numerical control uses
**100 maximum MuJoCo Warp solver iterations and 50 maximum line-search
iterations**. The neural number is **network updates per physics substep**.
Both neural implementations use FP32, compiled inference, clear history and
identical physics. One 40 ms policy action has four 10 ms ticks, each with two
5 ms physics substeps. The caller's CUDA graph is enabled; neural mode has no
numerical fallback.

The default is **256 environments**, seed 42 and **14 simulated seconds** of
success evaluation. Timing then uses 10 additional warmup actions and 100
measured actions. Those additional actions do not enter the success counts.
Success rate is successful episodes divided by completed episodes, including
autoresets; unfinished episodes at the end of the window are excluded. The JSON
also records first-episode outcomes for all 256 environments.
Override the defaults after the solver selection, for example:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh pr2 30 --num_envs 512 --duration-s 28
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh all --benchmark-steps 200
```

Use `--benchmark-steps 0` to evaluate success without speed measurement. Omitting
`all` also runs all seven configurations. Outputs are
`scripts/alphanist/results/mjwarp.json`, `legacy-{10,30,60}.json` and
`pr2-{10,30,60}.json`, with matching console logs. Rerunning a configuration
replaces that configuration's output. JSON includes counts, per-variant
outcomes, timing samples, runtime versions and source/checkpoint hashes.

Physics time is the sum of CUDA-event times around the four existing physics
graph replays per policy action, measured over the **entire environment batch**.
It includes collision, solving, integration and graph-contained actuator/sensor
work. It excludes policy inference, observations, rewards and resets outside
those graphs. Actions requiring recapture or extra graph replays are excluded
from physics statistics, with exclusion counts reported. Rollout wall time
includes policy inference, environment stepping and resets, with synchronization
at each action. Both measurements exclude compilation and warmup.

Physics steps/s is `num_envs * 1000 / median physics batch-action ms`.
Rollout steps/s is `num_envs * 1000 / mean rollout batch-action ms`.
**One step means one policy action in one environment**, not one physics substep.

## Measured 256-environment results

Measured on 2026-12-02 using one RTX 5090, FP32 compiled neural inference,
seed 42 and the defaults above. All milliseconds are **median time per policy
action for the entire 256-environment batch**. An action advances each
environment by 40 ms through eight 5 ms physics substeps.

| Constraint optimizer | Iterations per physics substep | Successful / completed episodes | Physics (ms/action) | Full rollout (ms/action) | Full rollout (env-steps/s) |
|---|---|---:|---:|---:|---:|
| MuJoCo Warp | Up to 100 solver; up to 50 line-search | 406/479 (84.8%) | 7.04 | 14.57 | 19,591 |
| Older NeIO | 10 neural updates | 78/292 (26.7%) | 33.81 | 41.78 | 6,336 |
| Older NeIO | 30 neural updates | 203/345 (58.8%) | 87.93 | 95.76 | 2,723 |
| Older NeIO | 60 neural updates | 309/418 (73.9%) | 169.30 | 177.41 | 1,455 |
| PR #2 NeIO | 10 neural updates | 85/296 (28.7%) | 58.60 | 66.76 | 3,930 |
| PR #2 NeIO | 30 neural updates | 185/324 (57.1%) | 162.26 | 170.49 | 1,519 |
| PR #2 NeIO | 60 neural updates | 283/387 (73.1%) | 317.93 | 327.63 | 788 |

These are single-seed, short evaluations; exact success counts can vary across
reruns. All seven runs supplied 100 valid physics timing samples with zero
excluded actions. Full rollout includes policy inference and environment work;
its throughput uses the mean action time, while the latency columns show medians.
The full counts, per-variant outcomes, individual timing samples, runtime
versions and source hashes are in [benchmark-256.json](benchmark-256.json).

## Earlier 64-environment measurements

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

Earlier validation of the public setup completed both 64-environment runs:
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

`benchmark.py` owns optional timing of existing graph replays and restores its
instance instrumentation on exit. `replay.py` is the composition root: it selects
the task, policy and optimizer and attaches the shared physics to Isaac Lab's
solver lifecycle. `physics.py`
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
