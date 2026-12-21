# SolverNeDO design

- Build one public solver with one rigid coordinate mode per instance.
- Read the [source review](inputs/solver-review.md).
- References use `newton-neural` at `a0099d8`, reduced files at `480fceb` and Newton 1.8.0 under `newton/_src/`.
- The pseudocode shows where SolverNeDO selects the calculation. Keep each trained objective.
- Review draft, 2026-12-21. See the [decisions](decisions.md) and [rebuild plan](plan.md). No runtime change.

## 1.1 Intent

The current position path reads one force evaluation for bodies and particles (`solver_nedo.py:576-611`).
The reduced path iterates on generalized acceleration before integrating once (`solver_nedo_reduced.py:218-230, 303-339`).
Both can share an optimizer lifecycle while retaining their numerical rules.

Read `rigid_optimizer.formulation` to choose maximal or reduced coordinates (Anka, 2026-12-21, chat).
The solver evaluates the physics and integrates the state.
Keep the original weights, features, physical residuals and integration rules (Anka, 2026-12-21, chat).
Allocate only the required buffers and bind the active optimizers.
Keep each instance's history independent, even when weights match.

## 1.2 Old and new

| | Today (file:line) | New |
| --- | --- | --- |
| Public solver | Maximal inherits VBD (`solver_nedo.py:50`). Reduced wraps MuJoCo (`solver_nedo_reduced.py:74-81, 129-149`). | One `SolverNeDO(SolverVBD)`. Reuse the VBD step for maximal and deformable solves. Initialize reduced solves independently. |
| Maximal | Bodies and particles read the same force pass (`solver_nedo.py:576-611`). | Retain rigid-only, deformable-only and joint rigid-deformable scenes on this path. |
| Reduced | Native acceleration solve on CUDA with complete moving trees (`solver_nedo_reduced.py:117-142`, `reduced.py:264-284`). | Preserve that contract. Use only the generalized reduced network. |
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

Use one rigid optimizer argument. There is no separate mode switch.
Resolve the optimizer before importing the backend or allocating its buffers.
Keep the existing defaults and omit unused families (`solver_nedo.py:286-287, 314-328`).

| Proposed call | Result |
| --- | --- |
| `SolverNeDO(model)` | Use the packaged maximal optimizer for active bodies and the packaged deformable optimizer for particles. |
| `SolverNeDO(model, rigid_optimizer=NeDORigid())` | Use maximal coordinates. |
| `SolverNeDO(model, rigid_optimizer=generalized_reduced)` | Use reduced coordinates with the supplied generalized optimizer and its trained weights. |
| `SolverNeDO(cloth_model, particle_optimizer=cloth)` | Bind the particle optimizer alone for a particle-only scene. |

Map `iterations` to the reduced path's `neural_iterations` (`solver_nedo_reduced.py:104-114`).
Retain direct reduced updates by default and the compatible search option (`solver_nedo_reduced.py:109-124, 329-357`).
Keep checkpoints and optimizer state out of the parent Newton model.

## 1.4 Input types

Each optimizer must declare or inherit a `formulation` class attribute (Anka, 2026-12-21, chat).
A custom optimizer can inherit directly from `NeuralDynamicsOptimizer` and declare the calculation it supports.
The solver reads the flag once at construction. If it is missing, construction fails before backend allocation or binding.
Omitting an optimizer argument still selects the packaged default when needed. Passing a custom optimizer without the flag is an error.

Proposed spelling, following the class attributes in `nedo/learned.py:62-68`.

```python
# In NeuralDynamicsOptimizer
formulation: ClassVar[Literal["maximal", "reduced", "deformable"]]


# In a custom optimizer that implements the reduced update
class MyReducedOptimizer(NeuralDynamicsOptimizer):
    formulation = "reduced"
    ...
```

| Argument | Packaged class | Proposed flag | Calculation |
| --- | --- | --- | --- |
| `rigid_optimizer` | `NeDORigid` | `"maximal"` | Maximal body pose updates (`nedo/rigid.py:64`, `solver_nedo.py:576-611`). |
| `rigid_optimizer` | `NeDOReduced` | `"reduced"` | Generalized acceleration updates (`solver_nedo_reduced.py:74-86`). |
| `particle_optimizer` | `NeDODeformable` | `"deformable"` | Particle position updates (`nedo/deformable.py:117`, `solver_nedo.py:645-669`). |

Here `NeDOReduced` denotes the proposed solver-facing class for the generalized network.
The reference class currently inherits `nn.Module` (`reduced.py:209-216`).
Check that each optimizer inherits `NeuralDynamicsOptimizer`. Reject unknown flag values and values incompatible with the argument before binding.
The flag stays on the class. It adds no checkpoint field or solver argument.

The reduced reference rejects particles and assumes matching layouts across worlds
(`solver_nedo_reduced.py:83-86, 119-120`). Check the model before binding.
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
        prepare native acceleration buffers and work for self._solve
    else:
        super().__init__(model, ...)  # SolverVBD
        allocate buffers for active bodies and particles
        prepare work for self._advance
    for optimizer in active optimizers:
        optimizer.bind(self)

step(state_in, state_out, control, contacts, dt, *, observables=None):
    if self._backend is not None:
        self._backend.step(state_in, state_out, control, contacts, dt, observables=observables)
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
This avoids VBD coloring requirements and VBD buffers
(`solvers/solver.py:592-646`, `solvers/vbd/solver_vbd.py:1593-1598`).
The existing MJWarp callback evaluates forward dynamics, runs the generalized acceleration
iterations and integrates once (`solver_nedo_reduced.py:129-149, 209-230, 303-357`).
Preserve the reference stream and inference contexts, omitted from the pseudocode.

Forward reduced `reset`, `notify_model_changed`, `observables`, `update_contacts` and
`get_max_contact_count` to the backend (`solver_nedo_reduced.py:193-216`).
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
| Builder attributes | open | Register both namespaces together or select one from the optimizer. | Finalize a model and inspect its attributes. |

## 1.8 Open questions for the reviewer

`register_custom_attributes(builder)` runs before model finalization and solver construction.
The two references register different namespaces
(`solvers/vbd/solver_vbd.py:2531-2553`, `solver_nedo_reduced.py:99-102`, `solvers/mujoco/solver_mujoco.py:1468-1486`).

1. Which attributes should `SolverNeDO.register_custom_attributes` register?
   - A. Keep the existing one-argument call and register both namespaces. The builder carries extra attributes and can defer optimizer selection until solver construction.
   - B. Accept an optional `rigid_optimizer` during registration. Use its flag to register only the required namespace. Default to VBD and check for mismatches at solver construction.
