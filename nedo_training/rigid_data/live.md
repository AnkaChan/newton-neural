# Live rigid episodes

Use [scene_timing.csv](scene_timing.csv) for the duration of live scenes. The keys are exact asset names or synthetic generator names. Both trainers can import [read_timings](episodes.py). The integration here runs the external Maximal trainer. The Reduced replay trainer and recorded FR3 and HARP readers still use their original windows.

## What happens at a reset

1. Build the initial state, choose the physical parameters and sample a new physics timestep. The fully local recipe uses 1–20 ms. Fast impact generators can lower the upper bound to limit travel to 30 mm per step. Keep that timestep for the episode.
2. Draw pre-roll uniformly between the scene's pre-roll limits in seconds. With probability `cold_fraction`, start learning immediately. Draw training time independently, uniformly in log seconds so short trajectories remain common.
3. Convert each duration separately with `ceil(seconds / dt)`. One phase can exceed its sampled duration by less than one physical step. Pre-roll never consumes the training interval.
4. Advance the current NeDO solver through both phases. Keep poses, velocities and history across the transition. A physical step ends after its assigned solver iterations finish. Count only those completed steps. The existing instability checks can terminate an episode early.
5. At every solver iteration, exclude pre-roll and frozen worlds from the loss, gradient divisor and training metrics. Divide summed gradients by the total number of contributing worlds across all ranks. Skip the weight update if the global count is zero or a proposal fails validation. Other worlds can train during a world's pre-roll. Near-equilibrium batches retain the one-step schedule every 20 iterations.

For a synthetic pulse, the reset clamps the delay to leave at least one loaded step. A zero-delay pulse applies before the first solve, including when the entire episode lasts one step.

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

Live capture reads `control.joint_f` in Newton velocity order. It holds each revolute or prismatic effort constant and adds the negative work $-\tau^T(q-q_{start})$ to the step energy. Here $q$ contains continuous joint coordinates. The command still acts with both PD gains at zero. Capture rejects a nonzero effort on an unsupported coordinate.

The authored start can match frame zero in an older evaluation bank. Keep such comparisons labeled as seen starts. Use distinct scene parameters or initial conditions for held-out tests. A 12-step recorded manipulation window cannot supply a ten-second command sequence. Keep those windows separate.

## Per-source timing screen, 28 December 2026

[All 90 decisions](timing_review.csv) compare the starting table with independently estimated windows. [The 28 candidates](timing_candidates.csv) are a subset for review. They do not form a complete recipe. The starting table remains unchanged.

The historical screen predates initial joint effort capture. Joint Impedance Heterogeneous, Operational Space Hybrid Force Motion and Omniwheel all had nonzero initial commands. All three are already excluded from the candidate set because they require controller updates. Their old measurements do not represent the corrected initial inputs.

The frozen one-ring RMS, local messages only, per-body absolute scale checkpoint at update 504,985 ran ten iterations per physical step. There were 1,037 calibration starts and 1,037 check starts. This screen estimates the probability of including motion events inside the learning interval. It does not measure trained network quality or task success.

- For each complete trace, use the peak change in linear velocity among bodies, the largest change in peak angular speed between recorded frames and the first change in contact count when present. The spin measurement loses changes of axis at constant speed. A previous diagnostic subtracted aliased CUDA graph output buffers. Its angular differences were discarded.
- Normalize cumulative changes in the two motion channels separately. Use the median time to 25% of movement for the pre-roll ceiling, bounded below by 40 ms and above by half the original mean total duration. Choose cold-start probability in 5-point increments from 25% to limit skipped events to 10% on calibration starts.
- Estimate the training ceiling from 1.1 times the 90th percentile of time to 95% of movement, between twice the training-time budget and the previous maximum. Solve for the lower bound matching the prior expected simulation time. Evaluate both laws on the same check traces with integer step rounding.
- Require six usable traces per split, complete inputs, no guard stops, positive calibration gain and at least two percentage points of mean check gain with a majority of check traces improving. Reject a drop of more than one point in coverage of the 95% motion time or a change above 1% in expected step cost. These are exploratory screening thresholds. The check split informed an earlier pre-roll revision.
- Trial counts include 39 stops across ten sources and 96 time-limited traces. Neither group contributes to event estimates. Of 90 sources, 22 lack time-dependent controls, seven further sources triggered a runtime guard, and 33 showed no clear improvement. The remaining 28 passed this screen. The median gain in the 28 was 13.13 percentage points. Changing only training duration gave a median 0.04 points with unconstrained cost.

Seeds were 51123 and 79129. Four under-sampled sources received supplemental 6–20 ms starts from seed 93131, alternating world indices between splits. The 17 random robot configurations used seeds 54191 and 80777 at 4–20 ms with a 24-million-pair buffer. A prior mixed diagnostic hit a CUDA memory error and another run dropped contact candidates. Both were excluded. Separate groups completed. The original mixed configuration still needs investigation.

## Optional pose perturbations during learning

The default maximum fraction is zero. Set `--iterate-perturbation` to change it. Repeat `--scene-perturbation SCENE FRACTION` for exceptions using the exact scene keys from the timing table. The separate one-step pools use `synthetic/equilibrium` and `synthetic/localized` when enabled. Scene values replace the default. Zero disables noise. Resume and rank checks include these settings.

For example, this candidate uses one-ring RMS, local messages only and per-body absolute scales. It tests a maximum random radius of 1% with clean near-equilibrium and Pyramid inputs. These are exploratory settings.

```bash
uv run --no-project -- bash run.sh fully-local-live "$NEW_OUTPUT" \
    --iterate-perturbation 0.01 \
    --scene-perturbation synthetic/equilibrium 0 \
    --scene-perturbation scene_pyramid 0
```

For each dynamic body and learning iteration, draw two independent isotropic directions. Draw each radius uniformly between zero and the configured fraction of the corresponding reference norm. Use metres for translation and radians for the rotation vector. At the first iteration, measure the displacement from the physical step start to the chosen initial guess. This Maximal path has no DAT truncation. Subsequent iterations use the preceding network update after applying its scale, excluding the previous noise. A zero reference stays zero.

Apply the perturbation in the body frame before evaluating the energy gradient. Rotate history into that frame. Keep the physical step start, inertial target and contact set fixed. The accepted iterate includes the perturbation, so it can affect subsequent simulation. Pre-roll, kinematic bodies and frozen worlds get no perturbation. The independent random stream does not advance scene sampling. Evaluation runs with noise disabled.

A frozen-network check of 384 near-equilibrium starts found 67 with zero initial force residual. Of those, 27 had a nonzero initial translation. A maximum radius of 1% made all 27 force residuals positive before the network acted. Uniform motion can have zero residual and still move far during a step. Keep clean examples of this behavior. This test measures sensitivity only.
