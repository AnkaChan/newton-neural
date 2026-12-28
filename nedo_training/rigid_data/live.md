# Live rigid episodes

Use [scene_timing.csv](scene_timing.csv) for the duration of live scenes. The keys are exact asset names or synthetic generator names. Both trainers can import [read_timings](episodes.py). The integration here runs the external Maximal trainer. The Reduced replay trainer and recorded FR3 and HARP readers still use their original windows.

## What happens at a reset

1. Build the initial state, choose the physical parameters and sample a new physics timestep. The fully local recipe uses 1–20 ms. Fast impact generators can lower the upper bound to limit travel to 30 mm per step. Keep that timestep for the episode.
2. Draw pre-roll uniformly between the scene's pre-roll limits in seconds. With probability `cold_fraction`, start learning immediately. Draw training time independently, uniformly in log seconds so short trajectories remain common.
3. Convert each duration separately with `ceil(seconds / dt)`. One phase can exceed its sampled duration by less than one physical step. Pre-roll never consumes the training interval.
4. Advance the current NeDO solver through both phases. Keep poses, velocities and history across the transition. A physical step ends after its assigned solver iterations finish. Count only those completed steps. The existing instability checks can terminate an episode early.
5. Mask pre-roll worlds out of the energy loss. Divide summed gradients by the total number of learning worlds across all ranks. Skip the weight update if every world is in pre-roll. Other worlds can train during a world's pre-roll. Near-equilibrium batches retain the one-step schedule every 20 iterations.

The table gives initial settings for testing. The fractions refer to resets. They do not specify fractions of GPU time.

| Scene | Pre-roll (s) | Training (s) | Cold starts |
| --- | ---: | ---: | ---: |
| Pyramid | 0–0.5 | 0.1–10 | 50% |
| Synthetic high-speed impacts | 0–0.02 | 0.05–5 | 50% |
| Synthetic chains | 0–0.25 | 0.05–10 | 25% |
| Random robot configurations | 0–0.08 | 0.02–2 | 25% |

For example, pre-roll of 0.12 s and training of 2.4 s at 4 ms require 30 and 600 physical steps. The first loss comes from step 31. The 600 training steps do not backpropagate through the entire trajectory.

## Prepare a Maximal runtime

Use the external training runtime from the local message and per-body scale experiments based on `1b8aa5f`. Run from the repository root. Supply the original runtime, a fresh directory, the training bank, cached Newton assets and the matching Python environment.

```bash
uv run --no-project -- bash scripts/shared_scenes/stage_live_maximal.sh "$MAXIMAL_RUNTIME" "$LIVE_RUNTIME"
export NEIO_BANK="$MAXIMAL_BANK" NEWTON_CACHE_PATH="$MAXIMAL_RUNTIME/assets" NEIO_PYTHON="$SCENE_PYTHON"
cd "$LIVE_RUNTIME"
uv run --no-project -- "$SCENE_PYTHON" -m unittest discover -s tests -p test_live_maximal.py
```

The staging script applies [the Maximal integration](integrations/maximal-episodes.patch) to a fresh copy. It leaves the original runtime and its recorded-data recipes available for reproducing prior runs. Set `SCENE_TIMING` to an absolute CSV path to override the bundled table. Use the same file on every rank. Training records the resolved ranges in the run configuration and checkpoint. A changed schedule requires a new run.

The training command below starts a new job on the allocated GPUs. It uses one-ring RMS, local messages only, per-body absolute scales and 5% near-equilibrium batches. Use the training service's normal checkpoint collection and final evaluation for production runs.

```bash
uv run --no-project -- bash run.sh fully-local-live "$NEW_OUTPUT"
```

## Input and evaluation limits

The live Newton path reads scene metadata and captures the inputs to the first solver call before the native solver integrates. It does not read recorded scene NPZ states. Robot banks still supply random forward-kinematics configurations. Synthetic generators create their own initial states. The Maximal driver uses initial controls and loads. It does not rerun an example's closed-loop policy over the trajectory.

The authored start can match frame zero in an older evaluation bank. Keep such comparisons labeled as seen starts. Use distinct scene parameters or initial conditions for held-out tests. A 12-step recorded manipulation window cannot supply a ten-second command sequence. Keep those windows separate.
