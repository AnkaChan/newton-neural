# NeDO rigid training

This directory trains the rigid optimizer of `SolverNeDO`. It holds the A7 recipe of the rigid
study: 80 chain worlds (12 of them with a pulse load) and 42 asset worlds in one batch, a network
of 455,048 weights, Muon and AdamW.

## The class that trains

`nedo_rigid.NeDORigidTraining` derives from `newton_neural.nedo.NeDORigid`:

```text
torch.nn.Module, Registered
  NeuralDynamicsOptimizer
    LearnedOptimizer
      NeDORigid                  the rigid optimizer of SolverNeDO
        NeDORigidTraining        the same network with weights that train
```

A class with the name `NeuralRigidOptimizer` does not exist in this repository, in its history or
in the source trainer. `NeDORigid` is the rigid class of the solver hierarchy, so it is the base.
The trainer evaluates the forward of the deployed `NeDONetwork`. It has no network of its own.

## Layout

- `train_rigid.py`: the training entry point.
- `run.sh`, `experiments/rigid/retrain_astra.sh`: the launchers of the recipe.
- `nedo_rigid/`: the trainable optimizer (`optimizer.py`), the differentiable rigid energy and
  solver (`energy.py`, `solver.py`), the world pools (`scenes.py`, `assets.py`), the CUDA graphs
  (`training_graph.py`).
- `multigpu.py`, `torchrun.sh`: data parallelism over the world batch on one node.
- `benchmarks/`: speed measurement (`launch.sh`, `measure.py`, `phases.py`), the parity replay
  against the original trainer (`parity.py`), a held-out score (`heldout.py`).
- `tests/`: unit tests.

## Run

Use the environment of the repository root. The trainer needs one CUDA GPU for each rank.

```bash
cd nedo_training/rigid
NEIO_RANKS=1 NEIO_PYTHON=python bash run.sh a7-uniform-dt NEW_OUTPUT TRAINING_BANK [trainer options]
```

`TRAINING_BANK` is the folder of recorded asset states (`*.npz` and `*.json`). It is not part of
this repository. `NEIO_RANKS` is the number of GPUs; the batch of 122 worlds is split over them.

Each save writes two files for each rank-0 step `N`:

- `weights_N.pt`: weights, configuration, optimizer state and step. It has the layout of the
  original trainer. `--resume` reads it, also when the original trainer wrote it.
- `nedo_rigid_N.pt`: the newton-neural checkpoint. `NeDORigid(checkpoint=...)` and `SolverNeDO`
  load it.

## Execution modes

| Option | Default | Effect |
| --- | --- | --- |
| `--graph-update` | on | One iteration of a pool (features, network, proposal, energy) and its weight gradient replay as two CUDA graphs. The kernels are those of the eager code. |
| `--compile-update` | off | With `--graph-update`: `torch.compile` fuses the kernels before the capture. Float32 rounds in another order. |
| `--graph-step` | on | The start of a time step, its end, the restart of a world and Newton's collision pass replay as CUDA graphs. |
| `--no-graph-update` | | The energy graphs of the original trainer (`--graph-energy`, `--graph-contacts`, `--graph-network`). |

The graphs are captured at the first update. A contact list that grows beyond the padded capacity
captures the update graphs again; the log has a `capture` event for each capture.

## Tests

```bash
cd nedo_training/rigid
python -m unittest tests.test_optimizer tests.test_training_energy
```

`test_optimizer` covers the class hierarchy, the training proposal against the kernels that the
class inherits on one `SolverNeDO`, the checkpoint round trips and a solver step with an exported
file. `test_training_energy` covers each speed technique against the code it replaces: the packed
reset and the host sampling against the original loop with SciPy rotations, the update graphs and
the step graphs against the eager functions, the collision graph against the collision pipeline.

## Speed

Measured on one NVIDIA L40 with a lock on the GPU, 122 worlds, one rank, float32. Each run warms up
for 100 updates and measures the next 300 updates, forward, backward and optimizer steps included.
The reference is the source trainer at `ca9a53a` in the same Python environment.

| Trainer | Updates/s (two runs) | Factor |
| --- | --- | --- |
| Reference | 15.9, 15.3 | 1.0 |
| This trainer, `--no-graph-update` | 29.6, 29.9 | 1.9 |
| This trainer, default | 35.1, 34.9 | 2.2 |
| This trainer, `--compile-update` | 61.5, 61.4 | 3.9 |

Longer runs with `--steps N` reach the long horizons and the large contact counts of the recipe
sooner. There the reference holds 12.7 updates/s (4,000 updates in 305 s to 315 s, two runs). The
default holds 38.9 updates/s (20,000 updates in 517 s) and `--compile-update` holds 80.6 updates/s
between its compiles (20,000 updates in 325 s, of which 67 s are two compiles after the start).

The techniques, in the order of their effect:

1. **Update graphs.** The training loop was bound by the host: each tensor operation costs about
   7 microseconds of Python and dispatch, and one update has thousands of them. Two CUDA graphs for
   each pool replay the iteration and its weight gradient. The backward graph runs before the host
   knows whether the update is valid; one host read decides for all pools.
2. **Compiled kernels** (`--compile-update`). Inside a graph the bound is the number of GPU kernels.
   `torch.compile` fuses the objective and the update rule to a few kernels before the capture. The
   pairing of compiled functions with forward and backward CUDA graphs is the technique of the
   batched trainer in `zhojyu/nedo` (`nedo/train/batch.py`).
3. **Contact gather.** The derivative of `xe[body]` adds each run of equal indices in one GPU
   thread. Most contacts have the world as one body, so that run grew with the contact count. Each
   contact now has a world row of its own.
4. **Step graphs.** The start of a time step, its end and the restart of a world are functions of
   tensors with fixed shapes; each replays as one CUDA graph. Newton's collision pass replays as a
   Warp CUDA graph.
5. **Host sampling.** The chain pool draws its start states with rotations in Python floats in
   place of SciPy objects and uploads all values of a reset at once. The random stream is the same.

Not used from `zhojyu/nedo`: its cache of derivatives across iterations. In this recipe some world
starts a new time step at almost every update, and the energy of all worlds is one evaluation.

## Parity

`benchmarks/parity.py` replays one update in this trainer and in the reference from one state, at
updates 1, 6 and 16 of a run, and compares forces, objective, poses, step scales, weight gradient
and weight change. It also evaluates the same update in float64.

| Mode | Weight gradient against the reference | Against float64 |
| --- | --- | --- |
| Reference, repeated | 4e-8 | 3e-3 to 6e-2 |
| Default | 8e-8 | 3e-3 to 6e-2 |
| `--compile-update` | 3e-4 to 2e-2 | 3e-3 to 4e-2 |

The numbers are relative L2 errors. Stiff joints (up to 6e7 N/m) limit what float32 can resolve:
the reference itself is 0.3 % to 6 % from the float64 gradient. The compiled kernels round in
another order and land as close to float64 as the reference does.

A training is chaotic: Newton's collision pass returns the contacts in an order that changes from
run to run, so two runs of one trainer with one seed diverge after some hundred updates. The modes
are compared by their statistics. After 4,000 updates from the same seed, on 128 held-out worlds
(`benchmarks/heldout.py`):

| Run | Mean relative decrease | Median | Worlds improved |
| --- | --- | --- | --- |
| New weights | 0.000 | 0.0000 | 12 % |
| Reference, run 1 | 0.035 | 0.0050 | 86 % |
| Reference, run 2 | 0.033 | 0.0048 | 87 % |
| Default, run 1 | 0.033 | 0.0048 | 86 % |
| Default, run 2 | 0.036 | 0.0048 | 87 % |
| `--compile-update`, run 1 | 0.035 | 0.0048 | 85 % |
| `--compile-update`, run 2 | 0.034 | 0.0049 | 86 % |

The decrease is that of the objective over five iterations of a time step. The modes differ by
less than the two runs of the reference do.

## Limits

- `--compile-update` compiles again when the contact count of a pool outgrows the padded rows
  (half as many spare rows as contacts). A compile takes 3 s to 37 s; a run of 20,000 updates had
  two of them after the start.
- One training run in the default mode stopped at update 2,100 with a CUDA launch failure. That
  run used an earlier form of the contact gather (`index_select`). The cause is not known. Runs
  after it did not repeat the failure: three of 4,000 updates with `CUDA_LAUNCH_BLOCKING=1` and
  one of 20,000 updates in each graph mode. A stopped run continues with `--resume`.
- The update graphs cover the A7 objective. A pool with Dahl friction, a kinematic target or the
  captured network (`--graph-network`) needs `--no-graph-update`.
- The environment of the measurements has torch 2.14.1+cu126 and warp-lang 1.18.0, because the
  driver of the machine supports CUDA 12.8. The lock file of the repository is unchanged.
