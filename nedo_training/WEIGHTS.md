# Shipped weight provenance

This file records which training setup here produced the weight that
`newton-neural` ships for the deformable (cloth) solver. The weight lives on the
`ankac/nedo-solver` branch at
`newton_neural/_src/nedo/weights/nedo_deformable.pt`. Its manifest names its
source; this file points that name at the config in this directory.

## `nedo_deformable.pt` (NeDODeformable)

| Field | Value |
| --- | --- |
| Manifest source | `grad_h3_logmag` |
| Config here | `configs/grad_h3_logmag.yaml`, then `configs/grad_h3_logmag_1m.yaml` |
| Training step | 1,000,000 |
| Initialization | inertia-velocity-only |

This is the equivariant design with two more inputs: a per-vertex local frame,
one step scale for the three axes, the gradients and updates of the last three
iterations, and the size of the gradient as one scalar input. The material
ranges are the narrow uniform ranges of `configs/local_iso_500k.yaml`.

The earlier shipped weight was `particle_local_iso_500k`
(`configs/local_iso_500k.yaml`, step 500,000, 9 inputs, history window 1).

### The network settings match

The weight's manifest `settings` and the config `network` block agree:

| Manifest setting | Value | Config switch |
| --- | --- | --- |
| `width` | 96 | `network.width: 96` |
| `depth` | 1 | `network.depth: 1` |
| `scale_size` | 1 | `network.isotropic_scale: true` (one step scale) |
| `vector_size` | 3 | each input vector has 3 components |
| `history_window` | 3 | `network.history_window: 3` |
| `input_size` | 22 | 7 vectors × 3 components + 1 scalar (see below) |
| `initial_scale` | 0.0001 | `network.initial_scale: 0.0001` (metres) |
| `equivariance` | local | `network.equivariance: local` |

The 7 vectors are the current gradient and, for each of the last 3 iterations,
the gradient and the update. The scalar is `log10` of the gradient RMS of the
object (`network.use_gradient_magnitude: true`). The network reads the vectors in
the local frame of the vertex. It reads the scalar as it is.

The training keeps the history and the step scale from one physical step to the
next. `NeDODeformable` does the same by default (`history_at_step_start="carry"`).

## Reproduce the historical training run

Use the [pre-migration revision](https://github.com/AnkaChan/newton-neural/tree/8b77d2d6987f835a7e7ab9581e6f21c6b1111878/nedo_training) for these commands. The current trainer uses SOMA v3 for new garment runs.

```bash
pip install -e .
# Prepare the garment and motion caches first (data is external, not in this repo):
python prepare_data.py --config configs/grad_h3_logmag.yaml
# Train the design for 500,000 steps:
python train.py --config configs/grad_h3_logmag.yaml --output runs/train/grad_h3_logmag
# Continue to 1,000,000 steps with the longer learning-rate schedule:
python train.py --config configs/grad_h3_logmag_1m.yaml \
  --resume runs/train/grad_h3_logmag/checkpoint.pt --output runs/train/grad_h3_logmag
```

The final checkpoint is `runs/train/grad_h3_logmag/weights_1000000.pt`.

## Notes

- The data roots in the configs (`data.vto_root`, `hood_root`, `ccraft_root`,
  `motion_root`, `smpl_model`) are relative paths. Point them at the datasets on
  your machine before training.
- The internal package name is `leco`.
- The rigid weight `nedo_rigid.pt` comes from a different study (source
  `a7-uniform-dt`, step 1,000,025, a larger network with a rotational step
  scale). Its setup is not in this directory.
