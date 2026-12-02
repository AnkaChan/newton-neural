# AlphaNIST: NeIO checkpoints with their own optimizers

The default comparison uses **each checkpoint with its own optimizer, feature
normalization and history handling**. `legacy` runs the older weights and optimizer.
`pr2` runs the unchanged weights and optimizer from
[newton-neural PR #2](https://github.com/newton-physics/newton-neural/pull/2),
commit `70a1b2fb2b53c05635bb32c22cd6d8ae4d7f8d23`. Both use the same physical solve
loop, task and policy. Nothing is trained.

The working integration uses **Newton collision detection and MuJoCo Warp
dynamics, actuation, constraints and implicitfast integration**. The selected NeIO
optimizer replaces the acceleration constraint optimizer. This uses internal
APIs of the pinned runtime.

This is a **pipeline comparison**, including the implementation and compilation
of each optimizer. The older path compiles the whole iteration and history update;
the PR path compiles only the network. Timing differences therefore include
compilation scope. The separate [weights-only experiment](benchmark-256-weights-only.json)
is retained and can be run explicitly with `--comparison weights-only`.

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

`legacy` selects the older weights and optimizer; `pr2` selects PR #2 weights and optimizer.
The numerical control uses **100 maximum MuJoCo Warp solver iterations and 50 maximum line-search
iterations**. The neural number is **network updates per physics substep**.
Both neural choices use FP32, clear history at each physics substep and identical
physics. The PR optimizer retains its own history representation within each solve.
This reproduces the previous PR replay's `clear` setting; the PR optimizer's library
default of carrying history across substeps is not used here. One 40 ms policy action
has four 10 ms ticks, each with two 5 ms physics substeps. The caller's CUDA graph is enabled; neural
mode has no numerical fallback.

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

## What each pipeline runs

| Setting | Older pipeline | PR #2 pipeline |
|---|---|---|
| Gradient normalization | One combined six-coordinate RMS per world | Separate force and torque RMS per articulation/object |
| Stored update history | Raw applied updates, divided by the current scale when read | Applied directions, normalized by the scale used for that update |
| History frame | Stored body-frame vectors | Stored vectors transported into the current body frame |
| Scale outputs per world | Six coordinate scales | One translation scale and one rotation scale |
| Initial translation / rotation scales | `1e-4` / `1e-4` | `1e-4` / `1e-4` |
| History pairs / reset | Three / clear each physics substep | Three / clear each physics substep |
| Compilation | Whole `iterate`: fullgraph, max-autotune-no-cudagraphs; `commit`: fullgraph | Network only: fullgraph, dynamic=False; features/history eager |
| Weight conversion | None | None |

The replay selects and binds each optimizer explicitly. The acceleration objective,
line search, accepted-update handling and physical stages remain shared. This is
the AlphaNIST acceleration integration, not the PR's VBD solver.

## Measured 256-environment pipeline results

Measured on 2026-12-02 using one RTX 5090, FP32, seed 42 and 256 environments.
Success evaluation covers 14 simulated seconds per environment. Each checkpoint
uses its own optimizer and history as described above. **Compilation scopes differ;**
**timings compare the complete pipelines, not checkpoint inference alone.**

Milliseconds are medians per policy action for the entire 256-environment batch.
Each action contains eight 5 ms physics substeps.

| Pipeline / control | Iterations per physics substep | Successful / completed episodes | Physics (ms/action) | Full rollout (ms/action) | Full rollout (env-steps/s) |
|---|---|---:|---:|---:|---:|
| MuJoCo Warp | Up to 100 solver; up to 50 line-search | 419/494 (84.8%) | 7.11 | 14.69 | 19,149 |
| Older weights + older optimizer/history | 10 neural updates | 73/296 (24.7%) | 33.74 | 41.44 | 6,488 |
| Older weights + older optimizer/history | 30 neural updates | 217/356 (61.0%) | 88.03 | 95.81 | 2,714 |
| Older weights + older optimizer/history | 60 neural updates | 335/444 (75.5%) | 176.15 | 180.95 | 1,413 |
| PR #2 weights + PR optimizer/history | 10 neural updates | 76/295 (25.8%) | 58.51 | 60.96 | 4,039 |
| PR #2 weights + PR optimizer/history | 30 neural updates | 202/332 (60.8%) | 161.99 | 169.83 | 1,527 |
| PR #2 weights + PR optimizer/history | 60 neural updates | 281/386 (72.8%) | 317.87 | 326.35 | 791 |

These are short, single-seed evaluations; counts can vary across reruns.
Success includes autoresets. All seven runs supplied 100 valid physics timing
samples with zero exclusions. Timing follows 10 additional warmup actions and
excludes compilation. Latencies are medians; throughput uses mean rollout time.
Full counts, first-episode outcomes, per-variant outcomes, raw timings and provenance
are in [benchmark-256.json](benchmark-256.json).

## Separate weights-only experiment

To put the PR weights into the older optimizer, use the explicit comparison flag
and a separate output file:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/alphanist/run.sh pr2 60 --comparison weights-only \
    --output scripts/alphanist/results/pr2-60-weights-only.json
```

In this experiment both choices use the older optimizer, normalization, history,
network implementation and compilation. Only the weights change.

All checkpoint parameter names match. All tensor shapes match except the last
scale-head layer: the older weights have six rows; the PR weights have two.
The loader repeats the PR translation row three times and its rotation row three
times: `[translation, translation, translation, rotation, rotation, rotation]`.
Every other tensor is copied exactly. The checkpoint files themselves are unchanged.
A numerical test checks the mapped network against the original PR network on
identical inputs.

The shared runtime keeps 42 inputs, width 192, three history pairs, six coordinate
scales initialized to `1e-4`, world-wide six-coordinate gradient RMS, raw applied
update history, and the same line search and accepted-update handling. Both choices
compile `iterate` with `fullgraph=True, mode="max-autotune-no-cudagraphs"` and
`commit` with `fullgraph=True`. This mode always selects the older optimizer/history implementation.

This experiment asks whether the new weights improve the existing working
pipeline. The PR checkpoint was trained with different normalization and history
conventions, so this controlled swap does not measure the best performance of its
original training-matched pipeline.

### Previous weights-only measurements

Measured on 2026-12-02 using one RTX 5090, FP32, seed 42 and 14 simulated seconds
per environment in weights-only mode. Both neural rows use the same compiled optimizer, history and feature
construction. All milliseconds are **median time per policy action for the
entire 256-environment batch**. Each action contains eight 5 ms physics substeps.

| Network weights / control | Iterations per physics substep | Successful / completed episodes | Physics (ms/action) | Full rollout (ms/action) | Full rollout (env-steps/s) |
|---|---|---:|---:|---:|---:|
| MuJoCo Warp | Up to 100 solver; up to 50 line-search | 416/490 (84.9%) | 7.13 | 14.62 | 19,324 |
| Older weights; shared optimizer | 10 neural updates | 78/306 (25.5%) | 33.86 | 41.33 | 6,541 |
| Older weights; shared optimizer | 30 neural updates | 205/335 (61.2%) | 88.02 | 95.97 | 2,720 |
| Older weights; shared optimizer | 60 neural updates | 339/426 (79.6%) | 170.18 | 178.41 | 1,446 |
| PR #2 weights; shared optimizer | 10 neural updates | 2/1159 (0.2%) | 35.59 | 43.52 | 5,911 |
| PR #2 weights; shared optimizer | 30 neural updates | 89/314 (28.3%) | 85.85 | 93.45 | 2,803 |
| PR #2 weights; shared optimizer | 60 neural updates | 96/290 (33.1%) | 167.08 | 174.01 | 1,478 |

These are single-seed, short evaluations; exact success counts can vary across
reruns. All seven runs supplied 100 valid physics timing samples with zero
excluded actions. Full rollout includes policy inference and environment work;
its throughput uses mean action time, while the latency columns show medians.
The full counts, per-variant outcomes, timing samples, runtime versions,
checkpoint hashes and shared optimizer source hashes are in
[benchmark-256-weights-only.json](benchmark-256-weights-only.json).

## Previous pipeline measurements

The [original 256-environment pipeline results](benchmark-256-pipelines.json) and
[earlier 64-environment results](measurements.json) are retained for provenance.
The original results were superseded as a checkpoint-only comparison; their
measurements remain valid for the pipelines identified in their metadata. They
changed the optimizer/history implementation along with the weights. The
older path compiled the whole iteration and history update, whereas the PR path
compiled only the network. Their timing gap must not be attributed to the
checkpoint alone. The original runner is preserved at commit
[`765c488`](https://github.com/ooctipus/newton-neural/tree/765c488ce054654e3ade0740db054fefca045129/scripts/alphanist).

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
the task, policy and experiment, constructs the optimizer and attaches the shared physics to Isaac Lab's
solver lifecycle. `physics.py` owns the acceleration/body coordinate map and one
common solve loop. Isaac Lab
owns task resets and outer graph capture. Newton and MuJoCo Warp own physical
stages. `legacy/` owns the older network, features and history implementation.
The PR optimizer remains in `newton_neural.neio`. The older checkpoint loader owns
the two-to-six scale-head mapping used only by the explicit weights-only experiment.
The replay always supplies an explicit optimizer builder to the physics constructor.
No second physics loop is introduced.

All physics functions outside the constructor were checked to be AST-identical
to the measured integration. The focused tests cover the physical objective's
gradient, accepted history and rollback, absence of numerical fallback, model
changes, graph capture and selective reset with both checkpoint choices. The
weight-mapping test checks the new network on identical inputs. Structural checks
reject duplicate physics, duplicate optimizer protocol ownership and implicit
optimizer selection through an omitted factory. Replay results record and assert
the actual optimizer type for the selected experiment.

```bash
lab="$PWD/scripts/alphanist/runtime/IsaacLab"
CUDA_VISIBLE_DEVICES=0 uv run --no-project --python "$lab/.venv/bin/python" python \
  -m unittest discover -s scripts/alphanist -p 'test_*.py' -v
```
