# Reduced NeDO for AlphaNIST

## Run the pretrained demo

Use a Linux machine with an NVIDIA GPU and a CUDA 13 compatible driver. The reference run used an L40.
Install Git, Git LFS and uv. On a minimal Ubuntu system, Isaac Lab also needs
`libgl1 libglib2.0-0 libxrender1 libxext6 libsm6 libegl1 libgomp1 libxkbcommon0 libxrandr2 libxi6`.
Run the following commands from the repository root.

```bash
bash scripts/alphanist/setup.sh
bash scripts/alphanist/run.sh
```

Setup downloads the pinned public Isaac Lab checkout, the NIST assets and the robot policy into
`scripts/alphanist/runtime/IsaacLab`. It creates a separate Python environment there. Run setup once.
To check the runtime, GPU and optimizer checkpoint without starting physics, run
`bash scripts/alphanist/run.sh --check`.

The default replay uses the [128 × 192 G2 checkpoint](../../newton_neural/_src/nedo/weights/alphanist_g2_128x192_500k.pt)
trained for 500,000 updates. It runs 256 environments for 14 simulated seconds, with 20 iterations
per physical substep. All joints share a version 10 network with 128 latent features and a 192-wide
MLP hidden layer. Each articulation has its own linear and angular step scales.
The network reads the previous log scales and predicts absolute log acceleration scales.
It carries history across substeps and applies direct updates without line search.

Setup and replay verify the checkpoint SHA-256 before loading it. The robot policy is a separate
file downloaded by setup. The first replay can take extra time to compile GPU kernels.
Each run prints the path to a fresh JSON file in `scripts/alphanist/results/`. Compare
`first_episode_successes` with `first_episode_completed`. At 20 iterations and 5 ms per substep, the FP32
width study recorded **988 of 1,280** successful first episodes (77.19%) across five evaluation seeds
(42, 142, 242, 342 and 442). The demo uses seed 42. The simulation is nondeterministic.

The [previous 192 × 768 G2 checkpoint](../../newton_neural/_src/nedo/weights/alphanist_g2_500k.pt)
is still available. To use it with `replay.py`, add these options from the repository root.

```bash
--nedo-checkpoint "$PWD/newton_neural/_src/nedo/weights/alphanist_g2_500k.pt" \
  --embodied joint --latent-size 192 --mlp-width 768 --history carry --scale-scope embodiment \
  --absolute-scale --previous-scale --acceleration-scale --iterations 20
```

To replay the [original G2 weights](../../newton_neural/_src/nedo/weights/alphanist_g2_v8_500k.pt)
at the same iteration budget, run `bash scripts/alphanist/run.sh --displacement-scale`.

To replay the previous [plain 96-wide checkpoint](../../newton_neural/_src/nedo/weights/alphanist_plain_96_500k.pt),
run `bash scripts/alphanist/run.sh --plain`. It uses separate weights for five embodiments, clears
history each substep and runs 30 iterations. Add `--check` to validate the selected model without simulation.

When running `replay.py` directly, NeDO inference without `--nedo-checkpoint` selects G2.
Use `--iterations` to change the budget. Training and custom checkpoints keep their explicit model settings.

## Time the demo

Use the pinned environment from setup or set `ALPHANIST_LAB` to an existing checkout with the same
revision, policy and Python environment. Run these commands separately on one GPU.

```bash
bash scripts/alphanist/run.sh --mjwarp --benchmark
bash scripts/alphanist/run.sh --benchmark
bash scripts/alphanist/run.sh --fast-inference --benchmark
```

The third command uses the same version 10 weights, joint graph, 128 × 192 network, feedback,
20 iterations and 5 ms substeps. It uses FP16 for the large matrix products with FP32 accumulation.
Physics, history, gradient normalization, residual connections and the last layer of each head use FP32.
The fused path computes the intermediate sparse forces directly. It runs the native constraint
evaluation after the last update so that integration sees the final reactions. Rounding can affect
trajectories. Omit `--fast-inference` to use the original FP32 path. The version 8 displacement
checkpoint requires the original path.

The JSON field `benchmark.physics_batch_action_median_ms` measures the captured physics graphs for
one 40 ms policy action across 256 environments. The field `benchmark.rollout_batch_action_median_ms`
includes policy inference, environment work and resets. The benchmark warms up for 10 actions after
the 14-second evaluation and measures the next 100. Compilation and graph capture are excluded.

### L40 results for the 128 × 192 demo

At 20 iterations, the seed 42 benchmark measured 15.62 ms for physics and 28.01 ms for a full
batch action with fused inference. The corresponding FP32 times were 50.41 ms and 63.20 ms.
The fused five-seed sweep recorded 979 successful first episodes out of 1,280.

### Earlier L40 results for the 192 × 768 checkpoint

Each run used one NVIDIA L40 with the pinned runtime. The times below are the medians of the five
per-seed medians. First-episode counts cover seeds 42, 142, 242, 342 and 442. To change the seed,
run `replay.py` with `--seed` and the same options as `run.sh`.

| Solver | Physics per action | Full rollout per action | Successful first episodes |
|---|---:|---:|---:|
| MuJoCo Warp | 8.74 ms | 21.16 ms | 998/1,280 |
| G2 reference, FP32 | 65.49 ms | 78.73 ms | 962/1,280 |
| G2 fused, mixed FP16 | 19.31 ms | 32.53 ms | 979/1,280 |

Fused G2 accelerated physics by 3.39× over the reference G2 and took 2.21× as long as MuJoCo Warp.
These runs measure throughput. The variation in task success does not establish a quality difference.
A 10× speedup over MuJoCo Warp would require 0.87 ms per batch action. In a separate seed 42 run,
CUDA events around the learned solve measured 13.80 ms of 19.44 ms, leaving about 5.64 ms for
collision detection and other work outside the solve.

## Optimizers

The three optimizer types share the `newton_neural.nedo` API.

| State | Optimizer | Solver |
|---|---|---|
| Maximal body poses | `NeDORigid` | `SolverNeDO` |
| Cloth and deformable particles | `NeDODeformable` | `SolverNeDO` |
| Generalized accelerations | Subclasses of `NeuralReducedOptimizer` | `SolverNeDOReduced` |

`SolverNeDO` can still advance rigid bodies and particles together. The reduced path uses MuJoCo Warp
(MJWarp) for rigid worlds. It keeps all joint, weld, limit and contact rows in one solve. There is no
joint VBD and MJWarp objective or two-way reduced and particle coupling in this release.

## Build a reduced optimizer

Create one instance per moving tree in the compiled MuJoCo model. AlphaNIST has the table, board, Franka,
fixture and held part in that order. Each instance covers all parallel copies of its tree. Each copy owns a
history of three gradient and applied displacement pairs.

```python
from newton_neural.nedo import NeDOFranka, NeDOFreeBody, NeDOReduced, SolverNeDOReduced

table = NeDOFreeBody()
board = NeDOFreeBody(share_with=table)
fixture = NeDOFreeBody(share_with=table)
part = NeDOFreeBody(share_with=table)
optimizer = NeDOReduced([table, board, NeDOFranka(), fixture, part], scale_by="embodiment")
optimizer.load_state_dict(trained_state_dict)
solver = SolverNeDOReduced(model, optimizer=optimizer, neural_iterations=10)
```

Here `model` is the Newton model and `trained_state_dict` is a matching NeDOReduced state dictionary.
The solver applies the full predicted step by default. Pass `line_search=True` at construction or use
`--line-search` in the demo, replay or door script to search along each direction. The fused path
and randomized training budgets require direct updates. The checkpoint records the training rule.
The solver option controls the rule at replay time.

`SolverNeDOReduced` implements Newton's `SolverBase` interface. It owns a MuJoCo backend for contact
conversion, state transfer and observables. Standard and fused inference use the same solver.
`Trainer` and `PairedAudit` in `pilot.py` run training and comparisons outside the inference loop.

Fresh direction heads start at zero. Use `pilot.build_optimizer` for the original version-one pilot files.
It preserves the inactive network branches for training across scenes. The version-one pilot checkpoints are local research
artifacts and are excluded from the package. Short pilot checkpoints still give large table reactions.

Omit `share_with` to specialize the free bodies independently. Sharing the network leaves optimizer state
independent. The scale head shares parameters. The `embodiment` setting gives AlphaNIST ten active scales.
The `world` setting pools all nodes to produce one translation and one rotation scale per world.
The door scene uses `NeDOReduced([NeDOFranka(), NeDOHinge()])` and three local scales.

## Fixed embodiments and generic reduced models

The 2026-12-15 design decision selects a dense encoder, residual MLP and decoder for a fixed embodiment.
Mix the owner's entire `n`-DOF gradient in one latent vector. Decode `n` directions and one scale per
active unit group. For Franka, `n = 9` includes both fingers. Concatenating the pilot's optional three
history pairs gives 63 inputs. Keep each owner's history separate and solve one coupled MJWarp problem.

The code below describes the existing pilot. Its `NeDOFranka` uses one round of neighbor averaging on a
fixed joint graph. Preserve this approach as a candidate for generic reduced models across joint trees.
The version-one pilot checkpoints used that graph and line search.

### Fixed AlphaNIST experiment

Use `--embodied plain` or `--embodied inertia` for direct learned steps. Each of the five owners has
independent weights, two log scales and three local history pairs. Batch the five dense networks with
the same matrix shapes, 64 → W → 256 → W → 16. The decoder uses the first 6 or 9 channels for direction
and channels 9 and 10 for linear and angular scale changes. Ignore the remaining outputs. The learned
path in this experiment takes the full step during training and deployment. The numerical
solver still supplies training starts with its original Newton and line search caps.

Both arms keep all physical inertia in MJWarp. The control leaves free-root channels 42 through 51 at
zero. The other arm reads the live mass, COM offset and inertia about the COM in body axes, ordered
xx, yy, zz, xy, xz, yz. Apply asinh after dividing by 0.1 kg, 0.01 m and 1e-5 kg m² respectively.
Franka uses the same 63 inputs in both arms. Reject checkpoints from the other arm.

Run one training seed per arm. Give each rank 256 environments and a separate random stream starting
at 43 plus its rank. Both arms use the same stream assignment and network seed 394327. Average gradients
across ranks with NCCL before each Muon and AdamW step. Muon orthogonalizes each owner's matrices
separately. For eight ranks one update covers 2,048 worlds. Save one checkpoint after verifying the
replicas. Use the same mode for evaluation with seed 42, 256 worlds and 10, 30 and 60 iterations.

Set `--latent-size` to change W for all five owners. Use the same width when evaluating a checkpoint.
Omitting the flag preserves the original 96-wide model. The width study reuses the 96-wide runs and
adds widths 64 and 128 for each input mode. Keep the 256-wide residual intermediate layer fixed.
Compare first-episode success and reset counts at 30 iterations. Check 10 and 60 for sensitivity to
the iteration budget. A single training seed does not measure variance across seeds.

From the pinned Isaac Lab environment, run the following command once per mode and width with a fresh output path.

```bash
mode=inertia
width=64
uv run --no-project -- "$ALPHANIST_LAB/.venv/bin/python" -m torch.distributed.run --standalone --nproc_per_node=8 \
  scripts/alphanist/replay.py --isaaclab "$ALPHANIST_LAB" --comparison pipelines --num_envs 256 \
  --embodied "$mode" --latent-size "$width" --iterations 30 --seed 43 --train-updates 500000 --perturb-target-rad 0.001 \
  --benchmark-steps 0 --output "results/$mode-$width.json" presets=newton_mjwarp env.sim.physics.num_substeps=2 visualizer=none
```

## Add an embodiment

Derive from `NeuralReducedOptimizer`. Declare the joint types in MuJoCo order. The base class checks
the tree boundary, normalizes the current and stored gradients by the current local RMS for each unit,
and soft-clips the inputs. A hinge has no linear group. A slide has no angular group. A free root has
three coordinates of each kind. The shared joint optimizer also supports ball joints and floating roots.

```python
from torch import nn
from newton_neural.nedo import NeuralReducedOptimizer


class SlidingCarriage(NeuralReducedOptimizer):
    def __init__(self):
        super().__init__(["slide"])
        self.encoder = nn.Sequential(nn.Linear(7, self.width), nn.SiLU())
        self.direction = nn.Linear(self.width, 1)

    def forward(self, features):
        hidden = self.encoder(features)
        return hidden, self.direction(hidden).squeeze(-1).tanh()
```

The features have shape `[world, DOF, 7]`. Return node embeddings of shape `[world, node, width]` and bounded
directions of shape `[world, DOF]`. Keep contact coupling in the solver. It converts the proposed displacement
to acceleration by dividing by the squared timestep. Only the applied displacement enters history. With `line_search=True`,
one native line search chooses a multiplier for the whole world. In this mode a cost increase or nonfinite
trial restores the previous acceleration, refreshes the reactions and clears that world's history.
The deployed solver has no numerical fallback.

## Run the pilot

The library tests use the branch lock. The study uses Isaac Lab revision
`1dc8a6c39e4196a978710e0e49cde832194ccd1b` with its policy, USD assets and MJWarp revision
`18daa9abc88ec2b11c1676e93ab030e2defb9943`. Set `ALPHANIST_LAB` to that checkout.
From the repository root, use a fresh output directory and its existing Python environment.

```bash
study=scripts/alphanist
lab="$ALPHANIST_LAB"
out="$study/results/first"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python_cmd=(uv run --no-project --python "$lab/.venv/bin/python" python)
"${python_cmd[@]}" "$study/check_runtime.py" --isaaclab "$lab"
replay=("${python_cmd[@]}" "$study/replay.py" --isaaclab "$lab" --comparison pipelines
    --num_envs 256 --benchmark-steps 0 presets=newton_mjwarp env.sim.physics.num_substeps=2 visualizer=none)
"${replay[@]}" --solver nedo --line-search --iterations 10 --seed 43 --train-updates 800 --output "$out/local.json"
"${replay[@]}" --solver nedo --line-search --iterations 10 --seed 43 --scale-scope world --train-updates 800 --output "$out/world.json"
"${replay[@]}" --solver nedo --line-search --iterations 10 --duration-s 0.4 --nedo-checkpoint "$out/local.pt" \
    --audit-peer "$out/world.pt" --output "$out/paired.json"
"${python_cmd[@]}" "$study/door.py" --isaaclab "$lab" --lever 0.75 --output "$out/door.json"
```

Native training starts use the frozen policy and MJWarp numerical rollouts with 100 Newton and 50 line-search
iterations as caps. The loss uses the native energy gradient at the raw proposal. Only training and paired
audits use the numerical solve to advance the shadow experiments. Add `--perturb-target-rad 0.001` to
perturb about one quarter of training starts. The code restores the target and checks the original smooth force.
Use `--root-weights separate` to train distinct free-body branches. A paired audit varies either weight sharing
or scale scope. Omit `--audit-peer` for learned deployment. Add `--train-updates` and `--train-rollout learned`
with a checkpoint for online updates during learned rollouts. Loading weights starts a fresh optimizer.

## Frozen GPU inference for the plain model

Use the CUDA replay environment with Triton. The following example uses the replay command above and
a 96-wide plain checkpoint. Set `plain_checkpoint` to the path of its weights.

```bash
"${replay[@]}" --solver nedo --embodied plain --latent-size 96 --history clear --seed 42 \
    --nedo-checkpoint "$plain_checkpoint" --iterations 30 --duration-s 14 --benchmark-steps 100 \
    --fast-inference --precision fp16 --output "$out/plain-fast.json"
```

The default precision is FP32. With `--precision fp16`, the network stores packed features, matrix
weights and matrix products in FP16. The solver keeps FP32 physics, gradient normalization, step
scales and history. Each iteration refreshes native forces and computes the coupled gradient. The
solver computes the scalar objective and publishes the residual after the final update. All five
owners keep their trained weights. The fast path reuses its buffers during CUDA graph replay.

The fused reductions and activations can change rounding even in FP32. Compare task success and
residuals for each checkpoint and iteration budget. Omit both flags to run the reference path.
Training and paired audits use the reference path.

## Carry experiment

Train the plain 96-wide model with `--history carry --a8-budgets --iterations 30`. Add `--log-rms`
to the second run. Keep the same history and magnitude flags for inference. Omit `--a8-budgets`
and set a fixed evaluation budget. Checkpoint version 3 records the carry and magnitude settings.
The earlier version 2 checkpoints use `--history clear`.

Carry preserves three gradient and applied displacement pairs and both scales for each owner.
At substep boundaries, rotate free-root angular vectors into the current local frame. Translation
uses world axes. Hinge and slide histories stay on their joint axes. Restrict incoming scales to
a factor of 1e8 around their initial value of 1e-4. A world reset clears only that world's state.
MJWarp handles acceleration warm starts separately.

All carry arms use 128 → 96 → 256 → 96 → 16. The first 64 inputs retain the original layout.
Input indices 64 and 65 optionally hold the current linear and angular gradient RMS for each
owner, transformed by `10 * tanh(log10(rms) / 10)`. Zero maps to −10. All runs start with zero
weights on all extra inputs. The control leaves those inputs zero. The free owners have no
inertia inputs. The native objective still includes the full mass matrix.

For the scale ablation, add `--previous-scale` to the carry control for training and evaluation.
Leave `--log-rms` off. Before each iteration, input indices 66 and 67 hold the owner's incoming
linear and angular scale features. Each is `10 * tanh(log10(s / s0) / 10)`, computed from the
stored log scale. The reference `s0` is 1e-4 m or 1e-4 rad. A reset maps both inputs to zero.
The first iteration reads the bounded scales carried from the previous substep. Each later
iteration reads the last committed scales. The transform only affects the network input.
The scale update and the coupled MuJoCo objective stay the same. Checkpoint version 4 records
this input and requires the same flags on load.

The training budget is drawn per world at reset from `[1, 1, 2, 2, 4, 5, 5, 5, 10, 10, 20, 30]`.
MJWarp advances the physical state. The neural optimizer carries its own state between consecutive
training solves on that trajectory. The worlds advance physics together, so a world that finishes
early waits with its acceleration, history and scales frozen. Only active worlds contribute to the
global mean gradient. Metrics average the per-rank summaries. The number of active examples varies
by iteration. One update means one synchronized weight update across all workers.

### Absolute scale ablation

Add `--absolute-scale` to the plain 96-wide carry control for both training and evaluation.
Keep `--log-rms` off. Train with the same mixed budgets. Each owner predicts linear and angular
log scales directly in decoder channels 9 and 10. Initialize both trainable biases to
`ln(1e-4)`. Exponentiate each output once to scale the direction. No inference parameter
sets the starting scale. The optimizer stores the last scale for inspection only.

This arm keeps the three gradient and normalized displacement pairs across substeps. It omits
both the relative head's double-log transform and its addition to the prior log scale. The
comparison measures the combined change to the scale head. Version 5 checkpoints require
`--absolute-scale`. The coupled MJWarp objective and direct update rule are unchanged.

### Shared joint optimizer

Use `--embodied joint --latent-size 192 --history carry --scale-scope world` with the direct solver.
All joints use one network. Each articulation keeps separate state. The AlphaNIST entry point supplies
its five joint lists. The compiled MuJoCo DOF parents determine edges, including through fixed bodies.
Each node receives one mean message from itself and its parent and child joints. Each world has its
own graph. MJWarp computes all contact, inertia and constraint coupling in native coordinates.

Each joint has three linear and three angular slots. A slide uses the first linear slot and a hinge
uses the first angular slot. Ball joints fill the angular slots. Free joints use all six. Pack the
current gradient and three pairs of past gradients and normalized updates into 42 channels. Add six
presence bits. Compute RMS separately per articulation and unit before padding. Gather only active
output slots. The version 7 world baseline pools all joint states to predict one pair of relative scale updates.
Inactive units have no step. The checkpoint stores no joint count or scene topology.

Use `--embodied joint --latent-size 192 --history carry --scale-scope embodiment` for per-articulation scales.
A shared scale decoder reads the mean hidden state of each articulation separately. It predicts one
log step per active physical unit. A free body counts as one articulation. Every joint receives the
same optional pair of inputs as its siblings in the same articulation. Missing units get zero.
Supply the same flags for training and replay.

| Experiment | Additional flags | Inputs per joint |
|---|---|---|
| G1 | None | 48, relative scale update |
| G2 | `--absolute-scale --previous-scale` | 50, including soft-clipped natural log of the previous scales in version 10 |
| G3 | `--absolute-scale --log-rms` | 50, including soft-clipped log10 of the current gradient RMS |

G2 and G3 predict the absolute natural log of each step scale. New G2 runs use acceleration
units and start at zero log scale. The version 8 displacement experiments use ln(1e-4).

### Scale feedback experiments

Use the plain carry model for each experiment. Supply the same flags to training and replay.

| Experiment | Additional flags | Scale decoder |
|---|---|---|
| Relative with feedback | `--previous-scale` | Predict a relative change |
| Absolute with feedback | `--absolute-scale --previous-scale` | Predict the next log scale directly |
| Absolute with gradient magnitude | `--absolute-scale --log-rms` | Predict the next log scale directly |

Feedback reads the last committed scales, including across physical substeps. The relative and absolute
feedback arms use the same fixed input normalization and carry bound. The absolute decoder never adds
the previous scale to its output. Version 6 identifies the absolute model with feedback. Version 7
identifies the world-scale joint model. Log RMS remains a separate input option.

### Mix solver iterations within a training update

For direct G2 v10 training, use `--mixed-iterations` in place of `--a8-budgets`.
For example, this short run processes two full windows with 256 worlds per GPU.

```bash
lab="$PWD/scripts/alphanist/runtime/IsaacLab"
PYTHONPATH="$PWD:$PWD/scripts/alphanist" uv run --no-project -- "$lab/.venv/bin/python" \
    scripts/alphanist/replay.py --isaaclab "$lab" --solver nedo --comparison pipelines \
    --num_envs 256 --seed 43 --embodied joint --latent-size 128 --mlp-width 192 \
    --scale-scope embodiment --history carry --absolute-scale --previous-scale --acceleration-scale \
    --iterations 30 --mixed-iterations --train-rollout native --train-updates 190 \
    --perturb-target-rad 0.001 --benchmark-steps 0 --output scripts/alphanist/results/mixed.json \
    presets=newton_mjwarp env.sim.physics.num_substeps=2 visualizer=none
```

The native policy rollout advances all worlds together. The trainer buffers 12 consecutive MJWarp
problems per world on the GPU. Each world takes its own permutation of the budgets
`1, 1, 2, 2, 4, 5, 5, 5, 10, 10, 20, 30`. A world starts its next problem as soon as it finishes
its current budget. Each window has 95 proposed updates. The first update starts all worlds at
iteration 1. Later updates can combine several iteration indices. Training stops at the requested
number of accepted weight updates, even partway through a window.

Each world keeps its physical order, warm starts, previous scales and step history. Episode resets
take effect at the corresponding buffered substep. This requires extra GPU memory for the assembled
problems, including the constraint Jacobians. It changes the budget draw from once per episode to
once per substep and changes the relative weight of early and late iterations in the loss.
Compare both active sample counts and wall time at a fixed update count.

In the JSON output, `active_samples_by_iteration[k]` counts active worlds at iteration `k` across
all accepted updates and ranks. Index zero is unused. Divide `mixed_rank_updates` by the product of
worker count and `updates` to get the fraction of local batches with multiple active iteration indices.
The count in `perturbed_starts` includes the full captured window even when the last window ends early.
The demo checkpoint and inference loop are independent of this training option.

### Add synthetic scenes to each mixed update

Add `--synthetic-worlds 64` to the mixed training command above and choose a fresh output file.
With 256 AlphaNIST worlds per GPU, each update then draws 80% of its worlds from AlphaNIST and
20% from a synthetic scene when all worlds are active. The default is zero synthetic worlds.

| Scene | Reduced DOFs | Randomized at each reset |
|---|---:|---|
| Pusher | 8 | Initial hinge angle and extension, drive targets, block position and lateral velocity |
| Impact | 22 | Drop position and velocity, ball and hinge velocities, sphere velocity |

The pusher uses a driven hinge and slide to move a loose block. The impact scene drops a
floating three-link chain with a ball joint and a limited hinge onto a box near a moving sphere.
The synthetic chain uses 0.004 kg·m² of armature inertia and 0.06 N·m·s/rad of passive damping on
its ball and hinge joints. The original undamped chain developed unstable angular velocities in
native impact rollouts at 5 ms. Both scenes use Newton collision detection, the native MJWarp
objective and the AlphaNIST substep duration. The two scene families alternate every 12-substep window, starting with the pusher.
Each keeps its own trajectory while the other runs. Each resets after 96 of its own substeps.
A run of 190 updates covers both families once if all updates succeed.

The scene layouts use distinct forward and backward passes with the same G2 parameters. The trainer
divides the combined gradient sum by the total active world count across workers. It performs one
weight update per mixed batch. Each scene keeps its own contacts, history, scales and iteration
schedule. An invalid proposal in either source triggers the shared skip and recovery rule below.

The run manifest reports `global_training_worlds` including the synthetic batch. The top-level
iteration counts, cost changes, physical gradient norms and zero fractions describe AlphaNIST.
The parameter gradient norm covers both sources. See `synthetic_scenes` for the active samples per
iteration and native constraint counts for each family. Constraint counts cover all captured substeps,
including the full final window. The extra scenes require GPU memory and simulation time.

### Shared joint training recovery

During mixed-budget shadow training, all workers skip the optimizer and scheduler update
if any worker sees a nonfinite proposal, energy, gradient or head derivative, a zero step
scale, a nonfinite global parameter gradient norm or an empty global batch. The report
counts skipped attempts separately. The target counts only applied parameter updates.
A world with an invalid proposal keeps its prior acceleration, clears its optimizer history
and stops taking shadow steps until the native rollout resets it. Other worlds keep their
valid proposals. Inference has no skip, clamp or fallback added by this training change.

### Direct acceleration scales for G2

New G2 training runs predict absolute linear and angular acceleration scales in m/s² and rad/s²
from the first update. Use these model flags to train the demo architecture.

```bash
--embodied joint --latent-size 128 --mlp-width 192 --history carry --scale-scope embodiment --absolute-scale --previous-scale
```

The last scale layer starts with zero weights and biases. Reset sets both log scales to zero.
Each articulation carries its predicted log scales across substeps without a hard clamp.
The feedback features are `10*tanh(log_scale/10)`. Only the inputs are soft-clipped.
The shared decoder predicts new log scales and applies `exp` once. The solver adds direction times scale directly to
generalized acceleration. History stores the applied acceleration change divided by the predicted
scale. Neither training nor inference divides the update by the timestep squared.

Training saves version 10 checkpoints with `scale_units=acceleration`. Use the same model flags
and `--nedo-checkpoint` for replay. Replay reads units from the checkpoint.
Version 9 retains its original centered base-10 feedback and carry bound for compatibility. To reproduce version 8
displacement training or continue from version 8 weights, explicitly add `--displacement-scale`.

The default G2 weights were trained from scratch in acceleration units. The demo loads them
unchanged. The optional `--acceleration-scale` flag selects the same model as the default.

### Direct G2 width experiments

For shared joints, `--latent-size` sets the width of the encoder, residual stream and head inputs.
Use `--mlp-width` to change only the inner layer of the graph block. For example,
`--latent-size 192 --mlp-width 192` keeps the standard latent width and narrows the inner layer
from 768 to 192. For training and custom checkpoints, omitting `--mlp-width` selects four times the latent
width. Use the same two widths during training and replay. The checkpoint layout records both widths.

For a custom version 10 checkpoint, set the following replay options. Substitute the weights path
and the two widths used in training.

```bash
--nedo-checkpoint "$weights" --embodied joint --latent-size 96 --mlp-width 192 \
  --history carry --scale-scope embodiment --absolute-scale --previous-scale \
  --acceleration-scale --iterations 20 --fast-inference --precision fp16
```

The fused FP16 path requires both widths to be multiples of 32. The 96-wide model has a partial
64-column output tile. The kernel masks unused columns. The bundled direct G2 uses 128 × 192.

### Additional rigid scenes in mixed training

Use `--mixed-iterations --synthetic-worlds 128 --asset-bank /path/to/bank` with direct G2 training.
Keep the data directory outside the checkout. Use a trusted bank with a verified manifest.
Each worker pairs every live AlphaNIST world batch with one supplemental batch. Four successive
windows use a live synthetic scene, HammerInsertion, and two Newton layouts. The live scenes alternate
between pushing and impacts. Each worker cycles through the whole Newton catalog with a rank offset.
Workers share one network. Each scene has its own mass matrices, constraints and optimizer history.

Each NPZ holds contiguous 12-substep clips, one topology XML string and the packed MuJoCo inputs.
The manifest records the SHA-256 of each NPZ, window length and timestep. The XML supplies joint and
mass storage indices only. The training objective reads the recorded inertia, smooth forces, warm start
and pyramidal rows. CPU MuJoCo generated those inputs with synthetic controls. Contact generation can
differ from a live Newton rollout. A clip resets history at its first frame and keeps it across substeps.
The network never sees the recorded solution as a target. Reports include per-layout sample counts.

### Coupled interaction sampling

Use `--interaction-mix` with `--mixed-iterations --asset-bank PATH --num_envs 128 --synthetic-worlds 128`.
The manifest must list the coupled layout names in `interaction_layouts`. The catalog also includes
the original Newton layouts and HammerInsertion. An equal number of policy and supplemental worlds
gives AlphaNIST 50% of the scheduled samples. For each ten supplemental windows, six use coupled
interactions, two use other Newton assets, one uses HammerInsertion and one alternates between
pushing and impacts. That gives interactions 30% of the total. The final window can be partial.
All ranks enter live collision checks together. The recorded windows rotate across ranks so the eight
workers sample different layouts. Reports include the selected names and active counts for each layout.

### Sender decoder experiment

Add `--sender-decoder` to direct G2 training to transform each joint's encoded features once
before the direction branch averages messages. A shared linear, SiLU, linear network keeps
the latent width throughout. It has no positional or receiver inputs. Self edges also use
the transformed messages. The receiver residual keeps its original encoding.

The scale branch averages the unmodified joint features through the original graph block.
Both branches use the same block parameters and output normalization. The sender adds
33,024 parameters at width 128 and a second evaluation of the block. The shared layers
start with the same weights as in the control run. Training can change the scale predictions
through the shared parameters.

Pass a version 11 checkpoint to `--nedo-checkpoint` with the original joint model options to
replay it. The loader detects the sender module from the checkpoint. Use the reference
inference path for both arms. Fused G2 inference supports version 10 only.

### Experimental cross-articulation ablation

The matched v11 control uses the sender and no hierarchy. For v12 use the same direct joint G2
training arguments with `--sender-decoder` and one of the following options.

| Mode | Additional propagation |
| --- | --- |
| `--hierarchy local` | One weighted neighbor update per articulation |
| `--hierarchy component` | Neighbor update and connected-component mean |
| `--hierarchy unet` | Two matching and pooling stages, component mean, two skip-connected upsampling stages |

All graph variants pool the direction and scale features separately within an articulation, concatenate them
and project to 64 channels. Both branches receive residual updates. Isolated trees retain their G2 features.
The graph uses assembled Jacobian rows, including candidate contacts. The weight between two trees sums
the products of their Jacobian block norms times the native diagonal D over shared rows. This proxy stays
fixed within an inference solve. The native objective still updates active rows every iteration. The mixed
trainer rebuilds the graph on each shuffled batch of physical frames. Matching picks mutually strongest
neighbors, breaking exact ties by index. Cluster slots are padded. This is a reference implementation
for convergence studies and does not use fused inference.

The training catalog includes only the 2, 4 and 8 robot linked layouts. Two of every ten supplemental
windows use those layouts. Four use the other interaction layouts. The remaining four cover the other
assets, hammer insertion and live synthetic scenes. The AlphaNIST batch contributes half the training worlds.
Train and probe files share the same archive, but only names in the training manifest participate in sampling.
The separate `evaluate_links.py` script replays 32 fresh 12-frame windows for each of 2, 4, 8, 16, 32 and 64
robots. Its first 11 solves use 20 updates with carried history. The last solve is scored at multiple budgets.
This measures one-step residual reduction on native-driven states. See the saved report for the individual
ratios and nonfinite counts. The 16, 32 and 64 robot configurations test generalization across sizes.
