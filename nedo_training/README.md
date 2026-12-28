[NeDO rigid training data, split index and solver-specific readers](rigid_data/README.md)

# LeCO: Learned Cloth Optimizer

A learned cloth simulator with self-supervised training. Requires an NVIDIA GPU
with CUDA. Run the commands below from the repository root.

Each process uses one GPU. Select it with `CUDA_VISIBLE_DEVICES=0` or
`CUDA_VISIBLE_DEVICES=1`; it appears as `cuda:0` inside the process.

## Setup

```bash
conda env create -f environment.yml
conda activate leco
python -m pip install -e . --no-deps
```

## Prepare data

Set the dataset paths in `config.yaml`, then prepare the training assets once:

```bash
CUDA_VISIBLE_DEVICES=0 python prepare_data.py --config config.yaml
```

The default configuration expects HOOD, ContourCraft, VTO and SMPL assets under
`../datasets/`. Paths in YAML files are relative to the file containing them.
If the environment variable `NEDO_DATASETS` is set, a data path of the form
`<prefix>/datasets/<name>` is read as `$NEDO_DATASETS/<name>` instead, so one
config works on machines that keep the data sets elsewhere.

`configs/deformable_v2.yaml` is the recipe of the deformable data set v2: the
garment-on-body data plus random deformable unit tests (cloth pieces and tet
solids with colliders, clamps, pushers and grippers). It also needs the tet
meshes in `datasets/gaia-tet-meshes` (`*.npz` with `vertices` and `tets`);
without them the solids are random blocks only.

## Train

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config config.yaml --output runs/train
```

Resume with the same configuration:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config config.yaml \
  --resume runs/train/checkpoint.pt --output runs/train
```

To fine-tune, set `train.initial_checkpoint` to the input weights and adjust the
learning-rate schedule. Each save writes `checkpoint.pt`
for resuming and `weights_XXXXXX.pt` for inference.

The mean-aggregation GNN uses 10 node channels: current gradient, previous
gradient, previous actual update, and pin flag. It retains separate x/y/z step
scales. Training, material, timestep, contact, and solver settings live in
`config.yaml`.

## Infer

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py --config config.yaml \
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
