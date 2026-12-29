# Shared rigid corpus

Use this source to train Reduced and Maximal on the same initial conditions. It plugs into the [shared epoch and reader](../README.md#connect-a-trainer). The existing FR3, HARP, live and private samplers stay opt-in and independent.

## Generate a bank

Choose a trusted directory outside the checkout for `RIGID_DATA`. The basic build needs Python 3.12, NumPy and MuJoCo. It uses no downloaded models. Use the same MuJoCo version for recording and reading. Run from the repository root.

```bash
export PYTHONPATH="$PWD/nedo_training${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-project --python 3.12 --with numpy --with mujoco==4.0.2 \
  -m rigid_data.corpus "$RIGID_DATA" --count 20
```

This creates 300 episodes and 6,320 windows. For 102,000 procedural episodes and 2,148,800 windows use `--count 6800`. Use `--tasks push drawer` to select specific tasks. The half-open range starts at `--start` (default 0) and contains `--count` seeds per task. For parallel builds assign separate tasks or disjoint ranges to workers. Each successful episode commits independently to `$RIGID_DATA/corpus/<task>.sqlite`. Repeat the command to resume. A changed profile or MuJoCo version requires a fresh directory. Use a fresh directory for changes to generator code or external files too.

| Group | Tasks | Interaction |
| --- | --- | --- |
| Impacts | domino, bowling, tower | A projectile hits upright blocks, pins or stacks |
| Many bodies | bin, slalom | Mixed bodies fall into a bin or balls pass fixed obstacles |
| Linked bodies | pendulum | A swinging chain and loose target |
| Manipulation | sweep, push, pinch, insert, drawer | Revolute sweep, sliding pusher, parallel fingers and lift, peg and socket, loaded tray with stops |
| Locomotion | hopper, quadruped, hexapod, crawler | Floating bases with a sliding foot, alternating leg drives or a traveling joint wave |
| Optional PI | pi_billiards, pi_dominoes | Cue strikes or triggered chains from external layouts |

The robots use open-loop drives. Falls, missed grasps and blocked insertions are useful solver inputs. The corpus provides no task-success labels. Count seeds as randomized episodes. Mechanisms recur across episodes and splits.

## Optional NVIDIA Physical Interaction import

Use a local PI-1000 cache from [NVIDIA Physical Interaction](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes/tree/bdafca2a9c575629e47509f547e27ab7f3680369). Keep the original data card, attribution and OpenMDW 1.1 terms with the cache. Use the procedural tasks alone to avoid this dependency.

```bash
uv run --no-project --python 3.12 --with numpy --with mujoco==4.0.2 --with usd-core \
  -m rigid_data.corpus "$RIGID_DATA" --tasks pi_billiards pi_dominoes --pi "$PI_1000" --count 100
```

The cache needs a `manifest.csv` with `family,run,folder,camera,bodies,layout_sha256,usda_sha256`. Each folder relative to the cache must contain `<run>.usda` and `<camera>_static.json`. IDs follow sorted run names within each family. The importer checks layout uniqueness and source layer hashes. It reads the authored layer with OpenUSD Sdf, without composing external references. It reads masses and sliding friction from the static object records and converts USD angular velocities from world degrees/s to joint-local radians/s. It approximates rails with boxes, uses an infinite plane, and reconstructs centered box meshes and spheres with analytic inertia. The simulator generates new contacts and trajectories. The other eight PI families need separate geometry or mechanism adapters. The two supported families add 200 episodes and 3,200 windows.

## Sampling and training

[profiles.csv](profiles.csv) specifies the per-task timestep bounds in ms, pre-roll and learning bounds in seconds, cold fraction, windows per episode, sliding friction, density in kg/m³ and base PD gains. Use [scenes.py](scenes.py) for explicit masses in kg, dimensions in metres, joint limits, speeds and control laws. Each episode draws a uniform timestep, friction and density. Explicit masses override density. PI uses source masses and friction for moving objects. Position drives scale stiffness by a uniform factor in [0.75, 1.25] and damping by its square root. Angular gains use radians. Shared optimizer settings and solver iteration budgets stay with the trainer.

1. Draw model, durations and window selection from separate deterministic random streams keyed by task and seed. [SceneTiming](../episodes.py) samples uniform pre-roll, skips it on cold starts, and independently samples learning duration uniformly in log seconds. It rounds both up to physics steps.
2. Run MuJoCo through pre-roll and learning. Preserve physics state and warm starts at the boundary. Keep control targets constant for each 12-step block. Consider only full nonoverlapping blocks in the learning interval. Reserve a quarter for the largest changes in generalized velocity norm. Include a block with peak contact count and sample the rest without replacement. Reject warnings, nonfinite motion and episodes with no contact in eligible blocks.
3. Save self-contained MJCF, sampled qpos, qvel, warm starts and controls in a compressed payload with a checksum. The index stores source ID, dt, phase lengths, start steps and peak contacts. Reduced rebuilds native rows from each sampled state. Maximal imports the model in Newton and resets from matching body origin poses, COM twists and PD targets. Its search gap and contact radius are 1 mm for PI dominoes and 5 mm elsewhere. Each solver uses its own contact law and optimizer history. Pre-roll is part of recording. No learned history crosses a recorded reset.
4. Every 20 seeds per task contain 18 train, one validation and one test episode. All windows of each episode stay together. For tests of new mechanisms, reserve entire tasks separately. Larger window counts in the table give more training examples to those tasks.

Use the runtime setup from the [shared trainer guide](../README.md#connect-a-trainer). Pass the existing network and device for one solver. Process one index shard at a time to bound host memory. Visit each shard once per epoch. Choose enough episodes for the shard count. Each shard receives whole 20-seed cycles in round-robin order.

```python
from rigid_data.corpus.bank import windows
from rigid_data.readers import CoreReader
from rigid_data.recipe import load_epoch, training_epoch

reader = CoreReader(root, solver, network, device)
for part in range(shards):
    plan = training_epoch(
        windows(root, shard=part, shards=shards),
        solver=solver,
        batch_size=8,
        seed=epoch,
        include_flagged=False,
        private_batches={},
    )
    for request, batch in load_epoch(plan, solver=solver, core=reader, private={}):
        train_batch(batch)
```

Here `train_batch` is the trainer's native update. A batch contains one task, seed, split and timestep. The reader keeps the most recent model resident. Model compilation and contact generation can dominate small batches. Use `names=` on `windows` to select tasks. To mix with a local FR3/HARP bank, combine its shared windows with the corpus iterator before calling `training_epoch` and use the same root.

## Verify

Run the CPU tests with the build environment. Set `PI_1000` to include the optional import tests. After setting the external trainer paths and G2 checkpoint, run both CUDA checks. Each checks a two-window batch on the first training episode per task, including one forward and backward pass without a weight update.

```bash
source scripts/shared_scenes/env.sh
uv run --no-project -- "$SCENE_PYTHON" -m unittest discover -s nedo_training/tests -p 'test_rigid*.py'
uv run --no-project -- "$SCENE_PYTHON" scripts/shared_scenes/check_recipe.py reduced "$RIGID_DATA" --corpus
uv run --no-project -- "$SCENE_PYTHON" scripts/shared_scenes/check_recipe.py maximal "$RIGID_DATA" --corpus
```
