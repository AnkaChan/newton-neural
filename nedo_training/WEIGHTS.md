# Shipped weight provenance

This file records which training setup here produced the weight that
`newton-neural` ships for the deformable (cloth) solver. The weight lives on the
`ankac/nedo-solver` branch at
`newton_neural/_src/nedo/weights/nedo_deformable.pt`. Its manifest names its
source; this file points that name at the config in this directory.

## `nedo_deformable.pt` (NeDODeformable)

| Field | Value |
| --- | --- |
| Manifest source | `particle_local_iso_500k` |
| Config here | `configs/local_iso_500k.yaml` |
| Training step | 500,000 |
| Initialization | inertia-velocity-only |

This is the equivariant design: a per-vertex local frame, one step scale for the
three axes, narrow uniform material ranges, the full 500k schedule.

### The network settings match

The weight's manifest `settings` and the config `network` block agree:

| Manifest setting | Value | Config switch |
| --- | --- | --- |
| `width` | 96 | `network.width: 96` |
| `depth` | 1 | `network.depth: 1` |
| `scale_size` | 1 | `network.isotropic_scale: true` (one step scale) |
| `vector_size` | 3 | current gradient, last gradient, last update |
| `input_size` | 9 | 3 vectors × 3 components |
| `initial_scale` | 0.0001 | `network.initial_scale: 0.0001` (metres) |
| `history_window` | 1 | `network.history_window: 1` (default) |
| `equivariance` | local | `network.equivariance: local` |

## Reproduce

```bash
pip install -e .
# Prepare the garment and motion caches first (data is external, not in this repo):
python prepare_data.py ...
# Train the design for 500,000 steps:
python train.py --config configs/local_iso_500k.yaml --output runs/train/local_iso_500k
```

The final checkpoint is `runs/train/local_iso_500k/weights_500000.pt`.

## Notes

- The data roots in `configs/local_iso_500k.yaml` (`data.vto_root`, `hood_root`,
  `ccraft_root`, `motion_root`, `smpl_model`) are relative paths. Point them at
  the datasets on your machine before training.
- The internal package name is `leco`. The NeDO source name
  `particle_local_iso_500k` is the same setup under the NeDO naming; `particle`
  marks the deformable model family.
- The rigid weight `nedo_rigid.pt` comes from a different study (source
  `a7-uniform-dt`, step 1,000,025, a larger network with a rotational step
  scale). Its recipe is in `rigid/` (`run.sh a7-uniform-dt`); see `rigid/README.md`.
