# GPU placement for NeDO training

The planner assigns integer copies of a workload to ranks before the trainers build their pools.
The same Python package serves the three trainers. It has no dependency on a solver.
The planner uses the standard library. The runtime monitor uses the trainer's PyTorch installation.

## Use a plan

Start in this repository's `nedo_training` directory. Deformable training imports the package directly.
For a separate trainer, install just the placement package in its Python environment.
Use an absolute plan path so that launchers can change directories.

```bash
export PLACEMENT=$PWD/nedo_placement
uv run --no-project python -m nedo_placement "$PLACEMENT/examples/deformable.json"
```

The last command prints the assignment without building a simulation. Set one entry in `gpus` per
process in rank order. Give every rank the same JSON file. The examples describe short tests.
Measure actual device usage before relying on any example cost for another run.

| Setting | Meaning |
| --- | --- |
| `limit_mib` | Device budget in MiB, including fixed costs. Leave room below physical capacity. |
| `base_mib` | Fixed costs including the model, optimizer, runtime and shared buffers. |
| `speed` | Relative compute speed. The default is 1. |
| `items` | Counts the trainer should instantiate together for one copy. |
| `copies` | Total copies across all ranks. |
| `memory_mib` | Conservative incremental memory per copy, including dynamic buffers. |
| `compute_ms` | Estimated incremental work per copy on a reference GPU. |

The planner processes expensive groups first. It assigns at least one group to each GPU,
then favors the earliest projected finish among devices that fit the memory estimate.
A failed attempt retries with the largest memory users first. Failure stops startup.
This greedy search can miss a feasible packing. Keep coupled items together in a group.
The planner preserves all counts. The layout stays fixed throughout a run.

## External rigid trainers

The rigid training entry points live in separate checkouts. Apply the matching integration patch
once in a clean checkout of the indicated version. Both use the same installed package as the
deformable trainer. No simulator code is installed with the placement package.

| Trainer | Tested checkout | Patch relative to `$PLACEMENT` |
|---|---|---|
| Maximal | LearnedClothOptimizer at `387e433` | `integrations/maximal.patch` |
| Reduced | newton-neural AlphaNIST at `0ec9927` | `integrations/reduced.patch` |

```bash
uv pip install --python "$TRAINER_PYTHON" "$PLACEMENT"
git -C "$RIGID_CHECKOUT" apply --check "$PLACEMENT/integrations/$TRAINER.patch"
git -C "$RIGID_CHECKOUT" apply "$PLACEMENT/integrations/$TRAINER.patch"
```

Set `TRAINER` to `maximal` or `reduced` and `RIGID_CHECKOUT` to that repository root.
Run the maximal commands below from its `training_runtime` directory.

### Optional maximal training optimizations

For LearnedClothOptimizer at `387e433`, apply the [throughput patch](integrations/maximal-throughput.patch)
after `maximal.patch`. If you also use the optional interaction scenes, apply that patch before
the throughput patch. The throughput patch works with either scene mix.

```bash
git -C "$RIGID_CHECKOUT" apply --check "$PLACEMENT/integrations/maximal-throughput.patch"
git -C "$RIGID_CHECKOUT" apply "$PLACEMENT/integrations/maximal-throughput.patch"
(cd "$RIGID_CHECKOUT/training_runtime" && uv run --no-project -- "$TRAINER_PYTHON" -m pytest -q tests)
```

The patch reuses joint coordinates at reset and overlaps gradient reduction with simulation.
With explicit collision pairs, only worlds starting a new physics step need new contacts.
Newton's shape filters determine which pairs can collide. This removes the older trainer's
extra joint-based exclusion, so a body attached to the world can contact the ground if Newton allows it.

With `--graph-energy`, the trainer replays rigid motion calculations in CUDA graphs.
With `--graph-contacts`, a Warp kernel computes FP32 margin contact energies and their first
derivatives for the frozen contacts. Use `--no-graph-contacts` to compare against PyTorch
autograd. The trainer also uses autograd when the contact count exceeds graph capacity.
Inertia and joint energies still use autograd. The training command and world plan stay the same.
Recheck timing and peak memory on your hardware before selecting a larger batch.

## Automatic batch selection

With version 0.2.0 use one short sweep on matching GPUs. The sweep measures the full scene mix.
It uses one process per GPU. Pass an unused output directory and a device budget in MiB that
already leaves headroom. The example uses four L40s with the Data V2 training bank configured.

```bash
uv run --no-project -- "$TRAINER_PYTHON" -m nedo_placement.tune maximal --gpus 4 --limit-mib 38000 --out profile -- \
  bash run.sh absolute-data-v2 '{output}' --body-cap 16000 --sender-only --rigid-gradient asinh-h4 \
  --record-collision-inputs --scale-scope world --step-history carry --scale-feedback raw
```

The command after `--` is the normal training launcher. Use `{output}` as its run path.
For reduced use `--output '{output}.json'`. For deformable use `--output '{output}'`.
The tuner supplies the step count and `--world-plan`. Run each trial from scratch.
It sets `NEIO_RANKS` for the maximal launcher. For torchrun match `--nproc_per_node` to `--gpus`.
Use the same data, model and physics flags for the sweep and training.

| Trainer | One unit per GPU | Trial length |
|---|---|---|
| maximal | one recipe, 122 worlds with Data V2 or 244 with the optional diverse recipe | 50 updates, first 10 for warmup |
| deformable | two resident slots and one selected sample | 50 iterations, first 10 for warmup |
| reduced | four policy and four synthetic environments with mixed iterations | 285 updates, first reporting window for warmup |

The default tests 1, 2 and 4 units per GPU. Pass e.g. `--per-gpu 1 4` before `--` to change the candidates.
Keep the body cap, slot limits and replay bank compatible with the largest candidate.
After the first trial, the tuner projects the next size using the measured startup and peak memory.
It stops if the estimate exceeds the budget or a trial runs out of GPU memory. Other failures stop with an error.
The slowest rank determines throughput. Each trial has a separate folder with logs and training output.
`results.jsonl` records measurements. `world-plan.json` holds the highest measured throughput configuration.
The saved costs describe the entire batch on one GPU. They include fixed costs and synchronization.
Use the same GPU count and `--world-plan /absolute/path/to/profile/world-plan.json` on a fresh training run.
For unequal devices or a different mix use the explicit group format above.

## Trainer conventions

### Maximal

With Data V2 one `recipe` has 61 synthetic worlds plus one instance of each of the 61 assets.
The example gives four recipes to each of four GPUs. Set the per-source body cap high enough
for four copies of the 4,000-body cable pile. Use the existing bank and runtime setup.

```bash
NEIO_RANKS=4 bash run.sh absolute-data-v2 NEW_OUTPUT \
  --world-plan "$PLACEMENT/examples/maximal.json" --body-cap 16000 \
  --sender-only --rigid-gradient asinh-h4 --scale-scope world --step-history carry \
  --scale-feedback raw --record-collision-inputs --stop-after 30
```

For finer placement, use `chains` for one complete synthetic batch and individual asset names
as item keys. Each rank must receive chains and at least one asset. The total count of each
asset must match the global number of chain batches. For example, with two assets named
`big` and `small`, one group can have `{"chains": 1, "big": 1}` and another `{"small": 1}`.
Use the same global copy count for both groups. The gradient divisor is the global world count.

#### Optional interaction scenes

For the external maximal trainer at `387e433`, apply the
[interaction patch](integrations/maximal-interactions.patch) **after** `maximal.patch`.
If the placement patch from #12 is already present, apply only the interaction patch.
The existing `absolute-data-v2` command keeps its original mix.

```bash
git -C "$RIGID_CHECKOUT" apply --check "$PLACEMENT/integrations/maximal-interactions.patch"
git -C "$RIGID_CHECKOUT" apply "$PLACEMENT/integrations/maximal-interactions.patch"
cd "$RIGID_CHECKOUT/training_runtime"
uv run --no-project -- "$TRAINER_PYTHON" -m pytest -q tests/test_interaction_worlds.py
NEIO_PYTHON="$TRAINER_PYTHON" NEIO_RANKS=4 bash run.sh absolute-diverse NEW_OUTPUT \
  --world-plan "$PLACEMENT/examples/maximal-diverse.json" --body-cap 16000 \
  --sender-only --rigid-gradient asinh-h4 --scale-scope world --step-history carry \
  --scale-feedback raw --record-collision-inputs --stop-after 100
```

Each `absolute-diverse` recipe uses the same 61 assets and 61 original synthetic slots, plus
122 interaction slots. The example runs two recipes per rank for 488 worlds on each GPU
and 1,952 in total. The asset share falls from half to one quarter. To change the mix,
`--worlds` sets the total synthetic count and `--interaction-worlds` reserves part of it.
Use the same recipe when tuning and training.

The 24 families include closed linkages, branching trees, hanging panels, rolling and
stacking problems, and eight carriers. Each carrier supports five cargo layouts and three
mounts. The 120 combinations span 15 rounds of the sampler. One recipe includes 40 of
them. Ranks use consecutive interaction indices so the four-GPU example covers all 120.
Alternate rounds replace three repeated impact layouts with a new tree, panel network
and linkage. A pool fixes the body shapes and joint graph at construction. Resets sample
motion and physical parameters. Each interaction runs for at least eight physical steps
unless the solver reports a failure.

### Deformable

From this repository root, run the deformable entry point through torchrun with prepared datasets.

```bash
uv run --no-project -- "$TRAINER_PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 \
  nedo_training/train.py --config nedo_training/configs/deformable_v2.yaml \
  --world-plan "$PLACEMENT/examples/deformable.json" --output NEW_OUTPUT --steps 4
```

`slots` sets the resident episode count and `samples` the number drawn per update. Optional `static`
sets the number of static slots. Omitting it keeps the config value on each rank.
The training config still validates horizon limits and the number of samples.
All ranks sum gradients and divide by the global number selected. Rejected samples contribute zero.
If no rank has a valid sample, or the gradient sum is nonfinite, all ranks skip the update.
Each rank has its own sampler, episode checkpoint and logs in `rank-N/`.
Pass the run directory to `--resume` and keep the same layout. Every rank must have a checkpoint at the same step.

### Reduced

In the AlphaNIST checkout, add `--world-plan "$PLACEMENT/examples/reduced.json"` to the embodied
G2 training command in `scripts/alphanist/README.md`. The example needs two ranks and
`--mixed-iterations`. The plan supplies `policy` and optional `synthetic` counts instead of the CLI counts.
All ranks must use the same set of pools. Unequal counts require mixed iterations, which already
normalizes by global active worlds. Existing asset-bank limits and interaction ratios still apply.
Reported training metrics retain the trainer's rank averaging.

## Calibrate the budget

Run a short profile with `NEDO_PROFILE_PLACEMENT=1`. Each process prints `placement` at startup
and `placement_sample` during training. The optional profile synchronizes CUDA around gradient
reduction. The time includes waiting for other ranks. `other_ms` includes simulation, host work
and any other synchronization. Ignore initialization and compilation windows.
Measure two batch sizes for a workload. Use the difference in steady local time divided by the
difference in copies for an initial compute cost. Repeat for memory with high-contact cases.
Use conservative estimates for long trajectories, resets and changing mesh sizes.
Change costs and regenerate the assignment on a fresh launch.

The monitor checks device memory before construction and at sample boundaries. It sets the PyTorch
allocator limit to the device budget less observed non-PyTorch memory. Newton, Warp and other
allocators can allocate between checks. Their transient peaks can exceed the budget.
The device needs headroom even when the predicted assignment fits.
