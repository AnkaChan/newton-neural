# Rigid training data

[Generate a shared rigid corpus](corpus/README.md) for locomotion, manipulation and collisions. The generator stores models and sampled states outside the checkout.

[Live episodes](live.md) cover per-scene timing, cold starts and the Maximal training command.

[Inspect the 582 attempts in 3D](https://ankachen.com/artifacts/nedo-manipulation-review-20261228/index.html?view=both&iterations=60#fr3/handover/27) or [read the episode index](episodes.csv).

Reduced and Maximal use the same scene, initial conditions, commands and sampled times. Each trainer adds its own sources and owns its network, loss, optimizer, histories and checkpoint. The viewer's NeDO comparison trajectories, movies and kinematic references never supply training labels. Deformable training is unchanged.

| Input | Episodes | Train windows | Representation |
|---|---:|---:|---|
| [FR3](../../scripts/shared_scenes/README.md) | 372 | 3,840 | 12 workbench layouts, 1 ms physics, 20 windows per episode |
| [HARP](../../scripts/shared_scenes/harp/README.md) | 210 | 2,064 | Four policy groups, 240 Hz physics, 12 windows per episode |

Each training window spans 12 consecutive physics steps. The index covers 9,960 windows across all splits. Each row gives the episode, split, timestep in seconds, quality flags, first packed window index and list of raw start steps. The packed index counts windows within a task and split for FR3, or within a single episode for HARP. The row at offset `j` in packed window `i` is `12*i+j`.

- The training plan selects only `train`. Validation, test, development, stress and holdout remain separate. Both reposing policies keep each matched start in the same split. The splits share assets and layouts.
- `include_flagged` is explicit. False excludes 320 FR3 baton windows flagged for penetration and leaves 5,584 windows. True keeps all 5,904. Failures remain in both cases. The flag applies to FR3 diagnostics only. HARP has its own depth, saturation and tabletop reset columns in `harp/review/windows.csv`.
- [Reduced inventory](reduced.csv) lists 91 existing Newton, interaction, linked-grid and HammerInsertion sources from the G2 bank. [Maximal inventory](maximal.csv) lists 42 sources from the maximal runtime's Newton bank. These lists pin available files. Neither list enables a source by default. Choose names explicitly. Live policies and synthetic generators can supply further private batches.
- No training run, weighting ratio or default checkpoint is selected by this data change.

## Inspect or verify

From the repository root, the first two commands need only Python 3.12 and NumPy. The first reads the checked-in index. The second runs the index and sampler tests.

```bash
uv run --no-project --python 3.12 --with numpy -m nedo_training.rigid_data
PYTHONPATH=nedo_training uv run --no-project --python 3.12 --with numpy -m unittest discover -s nedo_training/tests -p test_rigid_data.py
```

Set `RIGID_DATA` to the directory containing `release/` and `harp/`. The Git branch contains the index, fingerprints, generators and readers. Large arrays and upstream assets stay in external storage. The HARP snapshot lacks a project-wide redistribution license. Keep its mirror and recordings local. Follow the FR3 and HARP links above to generate new banks. Set `SCENE_BANK=$RIGID_DATA/release` and `HARP_BANK=$RIGID_DATA/harp` for their scripts.

```bash
uv run --no-project --python 3.12 --with numpy -m nedo_training.rigid_data "$RIGID_DATA" --verify
uv run --no-project --python 3.12 --with numpy -m nedo_training.rigid_data.inventory reduced "$REDUCED_BANK"
uv run --no-project --python 3.12 --with numpy -m nedo_training.rigid_data.inventory maximal "$MAXIMAL_BANK"
```

The first verification checks the exact December 28 input bytes and window identities. New builds can differ across platforms. For a new bank, omit `--verify` and use `--export /new/path/episodes.csv` to produce a separate index after the structural checks. The two inventory checks compare the private NPZ files and counts. Use the individual collection scripts for provenance, source validation and trajectory replay.

## Connect a trainer

The two rigid runtimes are external, as in [GPU placement](../nedo_placement/README.md). Run each trainer in its own process. Set only the runtime paths that process needs.

- `REDUCED_ROOT` points to a newton-neural checkout with [the G2 AlphaNIST trainer at 0ec9927](https://github.com/AnkaChan/newton-neural/tree/0ec9927abde06ae976d5cc790455f1f4c28d0c8a/scripts/alphanist). `REDUCED_BANK` contains its manifest and recorded windows. For the component network set `G2_CHECKPOINT` to the compatible 128 by 192 checkpoint.
- `MAXIMAL_RUNTIME` points to the external rigid `training_runtime` containing `leco/_src/rigid`. The December 28 check used the rigid-history snapshot based on `1b8aa5f`. `MAXIMAL_BANK` contains the scene and robot NPZ files and their JSON metadata.
- `FR3_ASSET` points to the Newton Assets franka_emika_panda directory at `f8fb7abc`. `SCENE_PYTHON` points to the matching runtime's Python executable. The collection guides give the tested dependencies.

The following checks run one learned iteration and backward per batch using two windows from each of five core groups and two private batches. They leave the weights unchanged. Add `--all-tasks` to cover all 16 groups, including the flagged baton layout.

```bash
source scripts/shared_scenes/env.sh
uv run --no-project -- "$SCENE_PYTHON" scripts/shared_scenes/check_recipe.py reduced "$RIGID_DATA" "$REDUCED_BANK"
uv run --no-project -- "$SCENE_PYTHON" scripts/shared_scenes/check_recipe.py maximal "$RIGID_DATA" "$MAXIMAL_BANK"
```

Use [check_recipe.py](../../scripts/shared_scenes/check_recipe.py) for the actual runtime bindings. A trainer can consume its own epoch as follows. The caller supplies its network, device, private loader, batch count and quality policy.

```python
from rigid_data.core import read_core
from rigid_data.readers import CoreReader
from rigid_data.recipe import load_epoch, training_epoch

windows = read_core(root)
reader = CoreReader(root, solver, network, device)
source = solver + "/assets"
plan = training_epoch(
    windows,
    solver=solver,
    batch_size=worlds,
    seed=epoch_seed,
    include_flagged=include_flagged,
    private_batches={source: private_count},
)
for request, batch in load_epoch(plan, solver=solver, core=reader, private={source: sample}):
    train_batch(request, batch)
```

`solver` is `reduced` or `maximal`. Use the corresponding factory in [private.py](private.py) for `sample`. Register further zero-argument loaders by name, such as `reduced/alphanist` or `maximal/synthetic`. Give each name a batch count. The count controls the number of batches per epoch. Sample counts and loss weights remain the trainer's responsibility.

Each core epoch covers every selected window once. With the same seed, batch size and flag policy, both trainers visit the same core windows in the same order even if private counts differ. Batches never mix model layouts. The final batch in a group can be smaller. Consume it before requesting the next batch since the reader reuses runtime buffers. Distributed jobs must coordinate rank placement and collective counts in the trainer.

FR3 Reduced returns a native RecordedWindow. HARP Reduced returns a HarpWindow whose `frame(offset)` exposes captured elliptic problems, with one offset per world or a shared scalar. The trainer controls history transport across offsets. Binding a new optimizer on every frame would reset history. Maximal resets from the matching window starts in Newton and advances its own simulation. The maximal adapter converts velocities to the COM convention and maps HARP's saturated torques to equivalent instantaneous PD targets. Its collision, friction and actuator laws differ from MuJoCo. The source guides document the limits. The existing external trainers keep their previous default samplers until they call this interface.
