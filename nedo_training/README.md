[NeDO rigid training data, split index and solver-specific readers](rigid_data/README.md)

# LeCO: Learned Cloth Optimizer

A learned cloth simulator with self-supervised training. Requires an NVIDIA GPU
with CUDA. Run the commands below from the repository root.

Each process uses one GPU. Select it with `CUDA_VISIBLE_DEVICES=0` or
`CUDA_VISIBLE_DEVICES=1`; it appears as `cuda:0` inside the process.

## Prepare deformable data

From the repository root, install the [SOMA v3 cache](tools/soma/README.md) once on the machine that stages the training inputs.

```bash
uv run nedo_training/prepare_data.py
```

The installer downloads [SOMA v3 from ankachen.com](https://ankachen.com/artifacts/nedo-soma-v3/nedo-soma-v3.zip) without login. To use a local copy, pass `--source PATH` or set `NEDO_SOMA_ARCHIVE`. Use `NEDO_DATASETS` to change the parent of `nedo-soma-v3` for both installation and training. It defaults to `datasets` at the repository root. Allow 2.6 GB for installation and 1.56 GB afterwards. A repeated installation checks the existing files.

## Train

Stage the installed directory under `$NEDO_DATASETS/nedo-soma-v3` on each training worker. Run these commands in the training job.

```bash
uv run --project nedo_training python nedo_training/train.py --output runs/train
uv run --project nedo_training python nedo_training/train.py --resume runs/train/checkpoint.pt --output runs/train
```

The [default recipe](configs/deformable_v3.yaml) keeps the branch network and solver. It samples SOMA garments and procedural unit scenes with equal probability. It runs one million updates with timesteps sampled uniformly from 1.67 to 6.67 ms. The [placement guide](nedo_placement/README.md) covers multi-GPU jobs.

New garment runs require SOMA. The legacy recipe stays available for [fixed v2 validation](data_review/README.md) and resuming old checkpoints with their original `--config`. If you already have the legacy input assets, use `uv run --project nedo_training python nedo_training/prepare_v2.py` to prepare those caches separately. The v3 installer never touches them.

## Infer on a legacy sequence

From the training directory, use the configuration matching the checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py --config configs/deformable_v2.yaml \
  --checkpoint runs/train/weights_500000.pt \
  --sequence ../datasets/vto-dataset/dress/simulations/dress_shape01_01_01.pkl \
  --steps 300 --output runs/vto.npz
```

`--steps` counts physical simulation steps; omit it to run the remaining sequence.

## Run and render an example

`examples/checkpoints.yaml` names the retained 500,000-step checkpoint
`gnn_500k`. The example runner uses that checkpoint and the case configuration.
Use a new output directory for each run.

```bash
CUDA_VISIBLE_DEVICES=0 python examples/run.py \
  --config examples/configs/dlayers_00396.yaml --weights gnn_500k \
  --output runs/examples/dlayers_00396_gnn

python -m pip install pyvista pillow imageio-ffmpeg
python examples/render.py runs/examples/dlayers_00396_gnn --video
```

The output directory contains `rollout.npz` and the rendered `rollout.mp4`.
See [examples](examples/README.md) for available cases and
[benchmarks](benchmarks/README.md) for optimizer comparisons.

## Test

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 WARP_CACHE_PATH=/tmp/leco-warp \
  python -m pytest -q tests
```

Tests require the datasets above. See [tests](tests/README.md) for details.

### Fixed-schedule CUDA inference experiment

For cloth and tetrahedra, use an evaluation network, incremental DAT, dynamic detection
and the hash grid. Warm up before capture. Keep the solver, inputs and step
alive. Edit control tensors in place before each replay.

```python
from leco._src.solver.fixed_step import FixedStep

step = FixedStep(solver, initial, control, detections=1)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    step.record()
graph.replay()
```

Read positions and velocities from `step.state` and the device frame counter
from `step.frame`. Check `step.overflow` outside capture. A failed capacity
check or a pin outside the displacement budget blocks the commit and later
replays until reset. Increase `pair_capacity=(vt, ee)` or the grid row
capacities and rebuild for dense scenes. Reduce excessive pin travel.
Use `step.reset(initial)` to restart. This experiment schedules 1, 2 or 4
queries per step. Each proposal refreshes the planes while the displacement
bound stays anchored at the most recent query. The ordinary solver uses
a separate dynamic refresh policy with predictor retries.

For the fixed-schedule plane experiment, set `plane_attempts` between 1
(default) and 8. This cap applies to each proposal. Retries rebuild planes
from accepted positions with the same target, candidates and detection
reference. They stop when the largest coordinate change or remaining move
is at most 1e-8 m. This setting does not change training or dynamic DAT.
