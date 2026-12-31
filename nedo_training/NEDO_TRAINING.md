# NeDO training code (standalone port)

This directory is a standalone copy of the training code for the learned optimizer
(the solver that this repository ships as NeDO, `newton_neural/_src/nedo/`). It is
**not integrated** with the `newton_neural` package yet. It runs on its own, with its
own Python package named `leco` (the code's original name).

## Rigid training data

[Live episodes with per-scene pre-roll and simulation times](rigid_data/live.md) use the external Maximal trainer.

[Reduced and Maximal data](rigid_data/README.md) share a core of FR3 and HARP manipulation windows.
Each external rigid trainer can mix this core with its own sources. The following garment commands
apply to the deformable trainer.

## What is here

- `train.py` — training entry point. Trains the optimizer with gradients of the
  physical objective.
- `prepare_data.py` — installs and verifies the public SOMA v3 release.
- `infer.py` — runs a trained checkpoint on a sequence.
- `leco/` — the Python package the trainer and inference script import (`_src`: config, data,
  geometry, `nn`, `sim`, `solver`, `training`). The perf/fused-kernel experiments
  (`tensorcore_probe`) are left out; the training path does not use them.
- `configs/` — training configs. Each is one recipe (network switches, material
  ranges, schedule). `local_iso_500k.yaml` is the equivariant design; the
  `*_edge_*` and `*_h3_damped_wide_*` configs are the later variants.
  `grad_h3_logmag.yaml` and `grad_h3_logmag_1m.yaml` give the shipped weight; see
  `WEIGHTS.md`.
- `pyproject.toml` — packaging for `leco` (project name `learned-cloth-optimizer`).

## Run

From the repository root, stage the [SOMA v3 cache](tools/soma/README.md) with
`uv run nedo_training/prepare_data.py`. Use the same `NEDO_DATASETS` parent for
[training](README.md#train). The default [configuration](configs/deformable_v3.yaml)
uses no external tet meshes, grippers or legacy garment assets.
Use the [fixed v2 scenes](data_review/README.md) for checkpoint validation.

## Note

The internal package name is `leco`, not `nedo`. Renaming and integration with
`newton_neural` are future work.

## Multi-GPU training with a placement plan

The [placement package](nedo_placement/README.md) is included in this checkout. Launch `train.py` with
`torch.distributed.run` and `--world-plan PLAN.json`. A group specifies `slots` resident episodes,
`samples` per update and optionally `static` resident slots. Gradient sums use the global selected
sample count. Logs and checkpoints are separate under `rank-N/`. For a planned run pass the
run directory to `--resume`. Keep the same rank layout. The single-GPU command without a plan
still accepts a checkpoint file.

With `nedo-placement` 0.2.0, prefix the two-rank torchrun command with
`python -m nedo_placement.tune deformable --gpus 2 --limit-mib 38000 --out profile --`.
Use `--output '{output}'` and omit the step count and plan. Each unit contains two resident
slots and one sample per GPU. The selected plan is saved to `profile/world-plan.json`.
