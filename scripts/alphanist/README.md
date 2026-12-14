# Reduced NeDO for AlphaNIST

The three optimizer types share the `newton_neural.nedo` API.

| State | Optimizer | Solver |
|---|---|---|
| Maximal body poses | `NeDORigid` | `SolverNeDO` |
| Cloth and deformable particles | `NeDODeformable` | `SolverNeDO` |
| Generalized accelerations | Subclasses of `NeuralReducedOptimizer` | `SolverNeDOReduced` |

`SolverNeDO` can still advance rigid bodies and particles together. The reduced path uses MuJoCo Warp
(MJWarp) for rigid worlds. It keeps all joint, weld, limit and contact rows in one solve. There is no
joint VBD and MJWarp objective or two-way reduced and particle coupling in this release.

## Build a reduced optimizer

Create one instance per moving tree in the compiled MuJoCo model. AlphaNIST has the table, board, Franka,
fixture and held part in that order. Each instance covers all parallel copies of its tree. Each copy owns a
history of three gradient and applied displacement pairs.

```python
from newton_neural.nedo import NeDOFranka, NeDOFreeBody, NeDOReduced, SolverNeDOReduced

table = NeDOFreeBody()
board = NeDOFreeBody(share_with=table)
fixture = NeDOFreeBody(share_with=table)
part = NeDOFreeBody(share_with=table)
optimizer = NeDOReduced([table, board, NeDOFranka(), fixture, part], scale_by="embodiment")
optimizer.load_state_dict(trained_state_dict)
solver = SolverNeDOReduced(model, optimizer=optimizer, neural_iterations=10)
```

Here `model` is the Newton model and `trained_state_dict` is a matching NeDOReduced state dictionary.
Fresh direction heads start at zero. Use `pilot.build_optimizer` for the original version-one pilot files.
It preserves the inactive network branches for training across scenes. Checkpoints are local research
artifacts and are excluded from the package. Short pilot checkpoints still give large table reactions.

Omit `share_with` to specialize the free bodies independently. Sharing the network leaves optimizer state
independent. The scale head shares parameters. The `embodiment` setting gives AlphaNIST ten active scales.
The `world` setting pools all nodes to produce one translation and one rotation scale per world.
The door scene uses `NeDOReduced([NeDOFranka(), NeDOHinge()])` and three local scales.

## Add an embodiment

Derive from `NeuralReducedOptimizer`. Declare the joint types in MuJoCo order. The base class checks
the tree boundary, normalizes the current and stored gradients by the current local RMS for each unit,
and soft-clips the inputs. A hinge has no linear group. A slide has no angular group. A free root has
three coordinates of each kind. Ball joints and floating articulated robots are outside this pilot.

```python
from torch import nn
from newton_neural.nedo import NeuralReducedOptimizer


class SlidingCarriage(NeuralReducedOptimizer):
    def __init__(self):
        super().__init__(["slide"])
        self.encoder = nn.Sequential(nn.Linear(7, self.width), nn.SiLU())
        self.direction = nn.Linear(self.width, 1)

    def forward(self, features):
        hidden = self.encoder(features)
        return hidden, self.direction(hidden).squeeze(-1).tanh()
```

The features have shape `[world, DOF, 7]`. Return node embeddings of shape `[world, node, width]` and bounded
directions of shape `[world, DOF]`. Keep contact coupling in the solver. It converts the proposed displacement
to acceleration by dividing by the squared timestep. One native line search chooses a multiplier for the whole
world. Only the applied displacement enters history. A cost increase or nonfinite trial restores the previous
acceleration, refreshes the reactions and clears that world's history. The deployed solver has no numerical fallback.

## Run the pilot

The library tests use the branch lock. The study uses Isaac Lab revision
`1dc8a6c39e4196a978710e0e49cde832194ccd1b` with its policy, USD assets and MJWarp revision
`18daa9abc88ec2b11c1676e93ab030e2defb9943`. Set `ALPHANIST_LAB` to that checkout.
From the repository root, use a fresh output directory and its existing Python environment.

```bash
study=scripts/alphanist
lab="$ALPHANIST_LAB"
out="$study/results/first"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python_cmd=(uv run --no-project --python "$lab/.venv/bin/python" python)
"${python_cmd[@]}" "$study/check_runtime.py" --isaaclab "$lab"
replay=("${python_cmd[@]}" "$study/replay.py" --isaaclab "$lab" --comparison pipelines
    --num_envs 256 --benchmark-steps 0 presets=newton_mjwarp env.sim.physics.num_substeps=2 visualizer=none)
"${replay[@]}" --solver nedo --iterations 10 --seed 43 --train-updates 800 --output "$out/local.json"
"${replay[@]}" --solver nedo --iterations 10 --seed 43 --scale-scope world --train-updates 800 --output "$out/world.json"
"${replay[@]}" --solver nedo --iterations 10 --duration-s 0.4 --nedo-checkpoint "$out/local.pt" \
    --audit-peer "$out/world.pt" --output "$out/paired.json"
"${python_cmd[@]}" "$study/door.py" --isaaclab "$lab" --lever 0.75 --output "$out/door.json"
```

Native training starts use the frozen policy and MJWarp numerical rollouts with 100 Newton and 50 line-search
iterations as caps. The loss uses the native energy gradient at the raw proposal. Only training and paired
audits use the numerical solve to advance the shadow experiments. Add `--perturb-target-rad 0.001` to
perturb about one quarter of training starts. The code restores the target and checks the original smooth force.
Use `--root-weights separate` to train distinct free-body branches. A paired audit varies either weight sharing
or scale scope. Omit `--audit-peer` for learned deployment. Add `--train-updates` and `--train-rollout learned`
with a checkpoint for online updates during learned rollouts. Loading weights starts a fresh optimizer.
