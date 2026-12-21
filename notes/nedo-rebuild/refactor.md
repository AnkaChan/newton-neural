# SolverNeDO design

- Build one public solver with one rigid coordinate mode per instance.
- Start with the [core iteration design](iteration.md). See the [source review](inputs/solver-review.md) for the three references.
- References use `newton-neural` at `a0099d8`, reduced files at `480fceb` and Newton 1.8.0 under `newton/_src/`.
- Review draft, 2026-12-21. See the [decisions](decisions.md) and [rebuild plan](plan.md). No runtime change.

## 1.1 Intent

The current position path reads one force evaluation for bodies and particles (`solver_nedo.py:576-611`).
The reduced path iterates on generalized acceleration before integrating once (`solver_nedo_reduced.py:218-230, 303-339`).
Both can share an optimizer lifecycle while retaining their numerical rules.

Read `rigid_optimizer.formulation` to choose maximal or reduced coordinates (Anka, 2026-12-21, chat).
Keep the original weights, features, physical residuals and integration rules (Anka, 2026-12-21, chat).
Allocate only the required buffers and bind the active optimizers.
Keep each instance's history independent, even when weights match.

## 1.2 Old and new

| | Today (file:line) | New |
| --- | --- | --- |
| Public solver | Maximal inherits VBD (`solver_nedo.py:50`). Reduced wraps MuJoCo (`solver_nedo_reduced.py:74-81, 129-149`). | One `SolverNeDO(SolverVBD)`. Reuse the VBD step for maximal and deformable solves. Initialize reduced solves independently. |
| Maximal | Bodies and particles read the same force pass (`solver_nedo.py:576-611`). | Retain rigid-only, deformable-only and joint rigid-deformable scenes on this path. |
| Reduced | Native acceleration solve on CUDA with complete moving trees (`solver_nedo_reduced.py:117-142`, `reduced.py:264-284`). | Preserve that contract. Use only the generalized reduced network. Schedule particles independently. |
| Optimizers | Two learned subclasses and a reduced container derived from `nn.Module` (`nedo/learned.py:46`, `reduced.py:209-216`). | Every solver-facing optimizer inherits `NeuralDynamicsOptimizer`. Adapt the existing shared network inside the reduced subclass. |
| History | The position networks carry gradients and updates (`nedo/learned.py:226-239`). The reduced network keeps history by world and tree (`embodied.py:106-116, 139-152`). | Each optimizer owns its history. Each solver owns its predictor and physical warm start. |

## 1.3 Argument list

Constructor excerpt. Retain the existing maximal detector, initialization, material and collision options
(`solver_nedo.py:127-159`). The reduced options are proposals.

```
SolverNeDO(
    model: newton.Model,                                    # finalized Newton model
    *,                                                      # keyword only
    iterations: int = 10,                                   # neural iterations per step
    particle_optimizer: NeuralDynamicsOptimizer | None = None,  # packaged deformable when needed
    rigid_optimizer: NeuralDynamicsOptimizer | None = None,     # defaults to NeDORigid when needed
    precision: Precision | str | None = None,                # native path default
    compile: bool | None = None,                             # native path default
)
```

Resolve the optimizer before backend setup. No separate mode switch is needed.
Bind only active optimizers (`solver_nedo.py:286-287, 314-328`).
Map `iterations` to the reduced path's `neural_iterations` (`solver_nedo_reduced.py:104-114`).
Retain direct reduced updates by default and the compatible search option (`solver_nedo_reduced.py:109-124, 329-357`).
Keep checkpoints and optimizer state out of the parent Newton model.

**Optional builder registration** (Anka, 2026-12-21, chat). To load backend-specific scene attributes,
pass the optimizer class before importing the scene. Construct the solver with an instance using the same flag.

```python
optimizer_cls = NeDOReduced
builder = newton.ModelBuilder()
SolverNeDO.register_custom_attributes(builder, rigid_optimizer=optimizer_cls)
# Build or import the scene here.
model = builder.finalize()
solver = SolverNeDO(model, rigid_optimizer=optimizer_cls())
```

The class method accepts `rigid_optimizer: type[NeuralDynamicsOptimizer] = NeDORigid` as a keyword.
Read the flag without constructing a network. Maximal and particle-only calls use VBD registration by default.
Reduced calls use MuJoCo registration. Keep backend selection inside `SolverNeDO`
(`solvers/vbd/solver_vbd.py:2531-2553`, `solver_nedo_reduced.py:99-102`, `solvers/mujoco/solver_mujoco.py:1468-1486`).

Allow models built without registration. Preserve explicit settings and scene values. Let the active backend
resolve absent optional fields (`solvers/vbd/solver_vbd.py:803-817`, `solvers/mujoco/solver_mujoco.py:7258-7271, 8054-8055`).
Reject missing required data. Never infer the backend from `model.mujoco`, which Newton also creates for equality constraints (`sim/builder.py:2500-2504`).

## 1.4 Input types

Each optimizer must declare or inherit a `formulation` class attribute (Anka, 2026-12-21, chat).
Custom optimizers can inherit directly from `NeuralDynamicsOptimizer`.
The proposed type is `ClassVar[Literal["maximal", "reduced", "deformable"]]` (`nedo/learned.py:62-68`).
A missing flag fails validation before registration or solver setup.

| Argument | Packaged class | Proposed flag | Calculation |
| --- | --- | --- | --- |
| `rigid_optimizer` | `NeDORigid` | `"maximal"` | Maximal body pose updates (`nedo/rigid.py:64`, `solver_nedo.py:576-611`). |
| `rigid_optimizer` | `NeDOReduced` | `"reduced"` | Generalized acceleration updates (`solver_nedo_reduced.py:74-86`). |
| `particle_optimizer` | `NeDODeformable` | `"deformable"` | Particle position updates (`nedo/deformable.py:117`, `solver_nedo.py:645-669`). |

Here `NeDOReduced` denotes the proposed solver-facing class for the generalized network.
The reference class currently inherits `nn.Module` (`reduced.py:209-216`).
Check that each optimizer inherits `NeuralDynamicsOptimizer`. Reject unknown flag values and values incompatible with the argument before binding.

The reduced reference rejects particles (`solver_nedo_reduced.py:83-86, 119-120`). In the rebuild,
scope its checks to the native rigid state. Run the independent particle phases for either rigid mode.
Preserve the generalized network's joint masks, scale conventions and pooling
(`joint_optimizer.py:40-61, 150-192, 233-279`).
A per-tree history buffer does not require separate network weights for each mechanism.

## 1.5 Shared step data and persistent state

Use one `NeDOStateData` per solver instance for all active optimizers (Anka, 2026-12-21, chat).
Pass it to both `initialize(data)` and `iterate(data, clear_history)`.
Keep the existing optional body and particle views and scalar `dt` in seconds
(`nedo/optimizer.py:24-57`, `solver_nedo.py:549-566`).
Add optional views of the native reduced buffers. Leave unused fields at `None`.
The solver owns the buffers. No new fields are required on Newton's model or state.

B and P count local bodies and particles. W counts reduced worlds.
Q and V count native position coordinates and velocity degrees of freedom per world. Q can differ from V.

**Proposed fields in NeDOStateData**

| Field | Shape | Meaning |
| --- | --- | --- |
| `joint_q` | [W, Q] | Native MJWarp `qpos` in the order used by the network (`solver_nedo_reduced.py:277-289`). |
| `qacc` | [W, V] | Current generalized acceleration after warm start or update (`solver_nedo_reduced.py:159-164, 277-289`). |
| `residual` | [W, V] | Gradient of the acceleration objective at the current iterate (`solver_nedo_reduced.py:43-46, 159-164`). |
| `joint_dt` | [1, 1] or [W, 1] | Native time step in seconds, broadcast across DOFs for checkpoint conversion (`solver_nedo_reduced.py:319-322`). |

Populate the position, acceleration and time step views before initialization.
Refresh the residual before each call to `iterate`. Keep its native sign.
When search overwrites the residual buffer, preserve the pre-search values needed for history.

**Persistent state**

| Attribute | dtype, shape | Meaning |
| --- | --- | --- |
| last_gradient, last_update | float32 [N, D] each | One row per node. D is 6 for rigid bodies and 3 for particles (`nedo/learned.py:223-239`, `nedo/optimizer.py:89-92`). |
| adaptive_scale | float32 [B] or [P] | Separate predictor scales for the active position families (`solver_nedo.py:671-714`). |
| history | float32 [W, V, 3, 2] | Recent reduced gradient and realized direction pairs for the batched reference (`embodied.py:106-116, 139-152`). |

Keep the trained history conventions in the corresponding optimizer.
For rigid bodies, transport vectors to the current frame and record the applied direction
(`nedo/rigid.py:167-174, 212-227`).
For particles, record the applied displacement after truncation (`solver_nedo.py:645-669`).

**Reduced update and history** (Anka, 2026-12-21, chat)

The reduced optimizer returns a single `Δqacc` tensor of shape `[W, V]` in native velocity order.
The generalized network still predicts direction and log scales (`joint_optimizer.py:233-279`).
Move the following conversions from the reference solver into the optimizer. Keep the operation order
(`solver_nedo_reduced.py:319-357`).

| Checkpoint scale units | Proposal from `iterate` | History input in `commit(applied)` |
| --- | --- | --- |
| Acceleration | `direction * scale` | `applied / scale` |
| Displacement | `(direction * scale) / dt²` | `(applied * dt²) / scale` |

The optimizer retains the proposed log scales and the corresponding per-DOF scales until commit.
Use the native time step for each world.
The solver applies the proposal directly or runs the existing line search, then rolls back rejected worlds.
It calls `commit(qacc_after - qacc_before)` using the stored accelerations after rounding and rollback.
With search enabled, call `optimizer.reset(rejected_worlds)` after commit, then recompute the objective.
An accepted zero change must keep its history. Preserve the reference check for nonpositive scales even if the resulting change is finite.
Keep the physical acceleration warm start separate from the network history
(`solver_nedo_reduced.py:277-289`, `reduced.py:323-342`, `embodied.py:139-152`).

## 1.6 Pseudo code

```
class SolverNeDO(SolverVBD)

register_custom_attributes(builder, *, rigid_optimizer=NeDORigid):
    require a NeuralDynamicsOptimizer class with a rigid formulation
    if rigid_optimizer.formulation == "reduced":
        SolverMuJoCo.register_custom_attributes(builder)
    else:
        SolverVBD.register_custom_attributes(builder)

__init__(model, ...):
    if solver integrates bodies and rigid_optimizer is None:
        rigid_optimizer = NeDORigid()
    if model has particles and particle_optimizer is None:
        particle_optimizer = NeDODeformable()
    for optimizer in supplied or default optimizers:
        require a NeuralDynamicsOptimizer with a declared or inherited formulation
        check that the flag matches the argument
    validate model compatibility
    self._data = NeDOStateData()
    self.rigid_optimizer = rigid_optimizer
    self.particle_optimizer = particle_optimizer
    self._backend = None
    if rigid_optimizer is not None and rigid_optimizer.formulation == "reduced":
        SolverBase.__init__(self, model)
        self._backend = SolverMuJoCo(model, ...)
        self._backend._mujoco_warp_step = self._mujoco_warp_step
        prepare native rigid buffers and work for the shared iteration schedule
    else:
        super().__init__(model, ...)  # SolverVBD
        prepare VBD work for self._advance
    if particle_optimizer is active:
        prepare particle buffers, detection and truncation for either rigid mode
    for optimizer in active optimizers:
        optimizer.bind(self)

step(state_in, state_out, control, contacts, dt, *, observables=None):
    if self._backend is not None:
        self._backend.step(...)  # MJWarp callback runs reduced and active particle iterations
        return
    self._work.run(state_in, state_out, control, contacts, dt, observables)

_advance(state_in, state_out, control, contacts, dt, observables):
    self._first_iteration = True
    super().step(state_in, state_out, control, contacts, dt, observables=observables)
```

**Maximal and deformable.** Keep the existing VBD step sequence and NeDO overrides
(`solver_nedo.py:6-13, 331-371`, `solvers/vbd/solver_vbd.py:2993-3004`).
Both proposals use the same force evaluation before either update is applied
(`solver_nedo.py:576-611`). Keep the VBD reset and model refresh calls, including the guard
for refresh during construction (`solver_nedo.py:373-414`).

**Reduced.** Initialize common Newton state directly, then construct the MuJoCo backend.
This skips VBD rigid coloring and rigid buffers. Active particles still require VBD particle setup
(`solvers/solver.py:592-646`, `solvers/vbd/solver_vbd.py:1593-1598`).
The existing MJWarp callback evaluates forward dynamics, runs the generalized acceleration
iterations and integrates once (`solver_nedo_reduced.py:129-149, 209-230, 303-357`).
Preserve the reference stream and inference contexts, omitted from the pseudocode.

Forward only the rigid parts of reset, model refresh, observables and contact handling to the backend.
Keep particle state and outputs under NeDO control (`solver_nedo_reduced.py:193-216`).
Route reduced collision scheduling away from VBD defaults that read VBD-only fields
(`solvers/vbd/solver_vbd.py:5419-5441`). Guard inherited VBD-only operations such as
`rebuild_bvh` and `collect_rigid_contact_forces` against access to uninitialized state
(`solvers/vbd/solver_vbd.py:5201, 5582`).

Both branches follow the existing optimizer lifecycle (`nedo/optimizer.py:74-104`).
Call `initialize(data)` once per step, then `iterate(data, clear_history=(k == 0))` and
`commit(applied)` each iteration. Preserve the checkpoint's history policy (`nedo/learned.py:268-274`).
For reduced search, clear history only for rejected worlds.
On solver reset, reset the selected worlds' physical state and call `optimizer.reset(world_mask)`
for each active optimizer (`solver_nedo.py:373-390`, `solver_nedo_reduced.py:213-216`).

## 1.7 Forks

| Fork | Switch | Options | Ablation entry |
| --- | --- | --- | --- |
| Solver scope | closed | Anka, 2026-12-21, chat. One mode per instance. Defer coupling. | Standalone replays. |
| Optimizer argument | closed | Anka, 2026-12-21, chat. Use one `rigid_optimizer` argument for both rigid modes. | Constructor compatibility. |
| Optimizer flag | closed | Anka, 2026-12-21, chat. Read `formulation` from the optimizer class. | Test a direct subclass of `NeuralDynamicsOptimizer`. |
| Missing flag | closed | Anka, 2026-12-21, chat. Fail at construction if the optimizer lacks the class attribute. | Check both optimizer arguments. |
| Reduced update | closed | Anka, 2026-12-21, chat. Return `Δqacc`. Keep scale conversion and history normalization in the optimizer. | Compare proposals and committed histories. |
| Step data | closed | Anka, 2026-12-21, chat. Extend `NeDOStateData` with optional reduced views. | Check shapes, signs and buffer ownership. |
| Solver base | closed | Anka, 2026-12-21, chat. Inherit from `SolverVBD`. Initialize and step reduced solves independently. | Check both initialization paths and inherited methods. |
| Builder attributes | closed | Anka, 2026-12-21, chat. Select the registration method from the optimizer class. | Inspect fields after finalization. |
| Missing attributes | closed | Anka, 2026-12-21, chat. Use Newton defaults for missing optional fields. | Compare models built with and without registration. |
| Particle participation | closed | Run active particles in every iteration for either rigid mode. | Check reduced rejection with cloth. |
| MuJoCo options | deferred | Group native keywords or expose them individually. | Replay with a custom search limit. |

## 1.8 Open questions for the reviewer

1. Should cloth loads act back on a reduced body during the same step? See [the iteration design](iteration.md#26-decision-for-review).
