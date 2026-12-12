# NeDO training code (standalone port)

This directory is a standalone copy of the training code for the learned optimizer
(the solver that this repository ships as NeDO, `newton_neural/_src/nedo/`). It is
**not integrated** with the `newton_neural` package yet. It runs on its own, with its
own Python package named `leco` (the code's original name).

## What is here

- `train.py` — training entry point. Trains the optimizer with gradients of the
  physical objective.
- `prepare_data.py` — builds garment assets and motion-only caches for training.
- `infer.py` — runs a trained checkpoint on a sequence.
- `leco/` — the Python package the three scripts import (`_src`: config, data,
  geometry, `nn`, `sim`, `solver`, `training`). The perf/fused-kernel experiments
  (`tensorcore_probe`) are left out; the training path does not use them.
- `configs/` — training configs. Each is one recipe (network switches, material
  ranges, schedule). `local_iso_500k.yaml` is the equivariant design; the
  `*_edge_*` and `*_h3_damped_wide_*` configs are the later variants.
- `pyproject.toml` — packaging for `leco` (project name `learned-cloth-optimizer`).
- `rigid/` — the training of the rigid optimizer. Unlike the code above, it trains a class of
  `newton_neural`: `NeDORigidTraining` derives from `NeDORigid`. See `rigid/README.md`.

## Run

```bash
pip install -e .            # installs the `leco` package and its dependencies
python prepare_data.py ...  # prepare the garment and motion caches first
python train.py --config configs/local_iso_500k.yaml --output runs/train/local_iso_500k
```

Training needs garment and motion data prepared by `prepare_data.py`; the data is
not in this repository.

## Note

The internal package name is `leco`, not `nedo`. Renaming and integration with
`newton_neural` are future work.
