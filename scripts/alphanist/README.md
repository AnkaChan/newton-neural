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

The replay runs headless for 14 simulated seconds. The first run can take time to compile GPU kernels.
Each run prints the path to a fresh JSON file in `scripts/alphanist/results/`. Compare
`first_episode_successes` with `first_episode_completed`. The original evaluation recorded **186 of 256**
successful first episodes at seed 42 with 30 learned iterations per substep. The simulation is
nondeterministic. Individual runs can differ.

The included [500K checkpoint](../../newton_neural/_src/nedo/weights/alphanist_plain_96_500k.pt)
uses the plain 96-wide model, separate weights for five embodiments and direct updates without line search.
It clears history at each physical substep. It uses relative scale updates and no inertia features.
The optimizer is specific to this scene. The robot policy is a separate file downloaded by setup.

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
path takes the full step during training and deployment. It never searches or rolls back. The numerical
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
three coordinates of each kind. Ball joints and floating articulated robots are outside this pilot.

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
to acceleration by dividing by the squared timestep. One native line search chooses a multiplier for the whole
world. Only the applied displacement enters history. A cost increase or nonfinite trial restores the previous
acceleration, refreshes the reactions and clears that world's history. The deployed solver has no numerical fallback.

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
"${replay[@]}" --solver nedo --iterations 10 --seed 43 --train-updates 800 --output "$out/local.json"
"${replay[@]}" --solver nedo --iterations 10 --seed 43 --scale-scope world --train-updates 800 --output "$out/world.json"
"${replay[@]}" --solver nedo --iterations 10 --duration-s 0.4 --nedo-checkpoint "$out/local.pt" \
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

## Frozen GPU inference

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

Both carry arms use 128 → 96 → 256 → 96 → 16. The first 64 inputs retain the original layout.
Input indices 64 and 65 optionally hold the current linear and angular gradient RMS for each
owner, transformed by `10 * tanh(log10(rms) / 10)`. Zero maps to −10. Both runs start with zero
weights on all extra inputs. The control leaves those inputs zero. The free owners have no
inertia inputs. The native objective still includes the full mass matrix.

The training budget is drawn per world at reset from `[1, 1, 2, 2, 4, 5, 5, 5, 10, 10, 20, 30]`.
MJWarp advances the physical state. The neural optimizer carries its own state between consecutive
training solves on that trajectory. The worlds advance physics together, so a world that finishes
early waits with its acceleration, history and scales frozen. Only active worlds contribute to the
global mean gradient. Metrics average the per-rank summaries. The number of active examples varies
by iteration. One update means one synchronized weight update across all workers.
