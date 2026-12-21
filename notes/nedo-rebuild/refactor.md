# SolverNeDO

`SolverNeDO.step()` advances maximal rigid bodies and deformable particles by
one time step. It runs one iteration loop for the whole scene. In each round,
every active optimizer reads the same configuration before any position changes.

[Step pseudocode](#16-pseudo-code) · [Forces and optimizers](force-optimizer.md) · [Implementation plan](plan.md)

## 1.1 Public interface

`SolverNeDO(SolverVBD)` implements Newton 1.8.0's `SolverBase.step` contract
(`solvers/solver.py:1162-1185`). Import `SolverNeDO` from `newton_neural.nedo`.

```python
import newton
from newton_neural.nedo import SolverNeDO

state_in, state_out = model.state(), model.state()
control, dt = model.control(), 1.0 / 240.0
solver = SolverNeDO(model, collision_pipeline=newton.CollisionPipeline(model))
observables = solver.observables([SolverNeDO.ObservableKind.CONTACT_F])
solver.step(state_in, state_out, control, contacts=None, dt=dt, observables=observables)
```

```python
def step(
    self,
    state_in: newton.State,
    state_out: newton.State,
    control: newton.Control | None,
    contacts: newton.Contacts | None,
    dt: float,
    *,
    observables: SolverBase.Observables | None = None,
) -> None: ...
```

- `state_in` supplies the start state. The solver uses its body poses, body
  velocities and particle positions as working memory. `state_out` receives
  the final positions and velocities.
- `control` and `contacts` are required arguments. Each accepts `None`.
  Resolve a missing control with `model.control(clone_variables=False)`.
- With a solver-owned pipeline, pass `contacts=None`. The solver uses
  `solver.contacts` and rejects a second buffer. For caller-managed detection,
  run `pipeline.collide(state_in, contacts)` and pass that buffer. Without a
  contact buffer, enabled particle self-contact still runs.
- `dt` is in seconds. `step` returns `None`. Allocate observables before capture.
  For caller-managed detection, pass `contacts=contacts` to `solver.observables`.
  The keyword-only `observables` argument supplies the destination.

## 1.2 Responsibilities

| Owner | Responsibility |
| --- | --- |
| `SolverNeDO.step` | Run one loop, evaluate forces, apply changes, commit both updates and finalize the step. |
| `SolverVBD` | Provide model attributes, collision scheduling, prediction, truncation and velocity calculations. |
| `NeuralDynamicsOptimizer` | Define the [optimizer methods](force-optimizer.md#23-calls-within-a-round). |
| `NeDORigid` | Propose a center-of-mass translation and a rotation per body. |
| `NeDODeformable` | Propose a displacement per particle. |

For a box touching cloth, one contact evaluation supplies the particle force
and the reaction on the box. Both proposals use the same positions. The next
force evaluation sees both applied changes.

## 1.3 Construction

Call `SolverNeDO.register_custom_attributes(builder)` before importing a scene
that supplies VBD attributes. Use `builder.color()` before `builder.finalize()`
for particle and rigid groups. Set `include_bending=True` for bending edges.
`builder.set_coloring(particle_color_groups)` supplies only particle groups
(`sim/builder.py:13144-13183`).

```python
def __init__(
    self,
    model: newton.Model,
    *,
    iterations: int | None = None,
    friction_epsilon: float = 1.0e-2,
    dat_conservative_bound_relaxation: float = 0.85,
    integrate_with_external_rigid_solver: bool = False,
    initialization: str = "inertia-adaptive",
    contact_penalty: str = "cubic",
    particle_optimizer: NeuralDynamicsOptimizer | None = None,
    particle_enable_self_contact: bool = False,
    particle_self_contact_detector: str = "bvh",
    particle_self_contact_margin: float | None = None,
    particle_self_contact_gap: float | None = None,
    particle_vertex_contact_buffer_size: int = 32,
    particle_edge_contact_buffer_size: int = 64,
    particle_edge_parallel_epsilon: float = 1.0e-5,
    particle_topological_contact_filter_threshold: int = 2,
    particle_rest_shape_contact_exclusion_radius: float = 0.0,
    particle_external_vertex_contact_filtering_map: dict | None = None,
    particle_external_edge_contact_filtering_map: dict | None = None,
    rigid_optimizer: NeuralDynamicsOptimizer | None = None,
    rigid_joint_linear_ke: float | None = None,
    rigid_joint_angular_ke: float | None = None,
    rigid_joint_linear_kd: float | None = None,
    rigid_joint_angular_kd: float | None = None,
    rigid_soft_enable_dat: bool = False,
    collision_pipeline: newton.CollisionPipeline | None = None,
    collision_frequency: Mapping[SolverBase.CollisionSlot, int] | None = None,
    collision_frequency_type: Mapping[SolverBase.CollisionSlot, SolverBase.CollisionFrequencyType] | None = None,
    precision: Precision | str | None = None,
    compile: bool | None = None,
) -> None: ...
```

Use `Mapping` from `collections.abc`, `SolverBase` and `SolverVBD` from
`newton.solvers`, and `Precision` from `newton_neural.models`.
Pass the shared options to `SolverVBD.__init__` by name. Use
`rigid_compliant_alm=False`, `rigid_contact_history=False` and
`particle_enable_tile_solve=False` internally. NeDO uses fixed penalties.
The Newton API definitions are in `solvers/vbd/solver_vbd.py:439-499, 2531-2555`.

| Option | Resolution |
| --- | --- |
| `iterations` | Explicit count, then `model.vbd.max_solver_iterations`, then 10. A scene value of −1 selects 10. Reject other nonpositive scene values. |
| Joint stiffness and damping | Explicit value, then the matching `model.vbd` field. The defaults are 1e5 for linear and angular stiffness and 0 for damping. |
| `initialization` | `"inertia-adaptive"`, `"inertia-full"` or `"inertia-velocity-only"`. The initial iterate changes. The inertial target includes gravity and external forces in every case. |
| `contact_penalty` | Particle contacts use `"cubic"` or `"quadratic"`. Body-body contact uses the quadratic penalty. |
| `friction_epsilon` | Smooth friction below this slip speed in m/s. |
| `dat_conservative_bound_relaxation` | Use a factor strictly between 0 and 1 for both particle and rigid-soft truncation. |
| Self-contact | `"bvh"` or `"spatial_hashing"`. Active spatial hashing requires CUDA and a triangle mesh. Pass 0.0 m for an omitted gap so the margin is the interaction distance. The default margin is 0.2 m. |
| `precision`, `compile` | Accept `"fp32"`, `"tf32"`, `"fp16"` or `"bf16"`. Default to TF32 on CUDA and FP32 on CPU. Resolve TF32 to FP32 on CPU. Enable compilation by default on CUDA. |

Use Newton's scene validation (`solvers/vbd/solver_vbd.py:128-133, 803-844`).
Reject models with tendons. For a distance joint, apply the linear spring and
damper only when the anchor distance falls outside its limits. Exclude its
rows from the VBD constraint layout to avoid double counting.

## 1.4 Optimizer selection

The constructor argument determines the role. A custom optimizer can derive
directly from `NeuralDynamicsOptimizer`. Validate its type before binding it.
For an active role, `rigid_optimizer=None` selects `NeDORigid()` and
`particle_optimizer=None` selects `NeDODeformable()`. Leave inactive roles
at `None` and skip their weights and history buffers.

| Scene | Rigid optimizer | Particle optimizer |
| --- | --- | --- |
| Rigid chain | Active | Inactive |
| Cloth | Inactive | Active |
| Box and cloth | Active | Active |
| Externally driven bodies and cloth | Inactive | Active |

When a caller supplies body motion, body-particle contact uses the supplied end
pose in `state_out` and the start pose in `state_in`. NeDO writes particle motion only.
External rigid integration excludes particle-body attachments and
`rigid_soft_enable_dat=True` (`solvers/vbd/solver_vbd.py:925-929, 3299-3310`).

## 1.5 Step data and persistent state

One `NeDOStateData` per solver exposes views of the active buffers. Optimizers
read these views during a round. Absent fields are `None`. B counts bodies and
P counts particles.

| Field | Type and shape | Meaning |
| --- | --- | --- |
| `dt`, `contacts` | float, optional Newton contacts | Step duration and contact records |
| `body_q_prev`, `body_inertia_q`, `body_q` | float32 [B, 7] each | Start, inertial target and current pose of the body origin |
| `body_forces`, `body_torques` | float32 [B, 3] each | World force and torque about the center of mass |
| `particle_q_prev`, `particle_inertia`, `particle_q` | float32 [P, 3] each | Start, inertial target and current particle position |
| `particle_forces` | float32 [P, 3] | World force including inertia |

The solver owns separate proposal and applied-change buffers for each role.
Body updates have shape [B, 6] and particle updates have shape [P, 3].
The solver owns predictor scales. Each optimizer owns its graph, features,
step scales and history. The arrays stay on the model device.

## 1.6 Pseudo code

The solver owns the loop. The following calls use the Newton VBD phase names
and argument order (`solvers/vbd/solver_vbd.py:2937-2998, 3037-3048`).
The phase description omits the Torch inference context and buffer conversions.

```
SolverNeDO.step(state_in, state_out, control, contacts, dt, *, observables=None):
    contacts = _resolve_step_contacts(contacts)
    validate_observables(observables, contacts)
    _require_unreduced_contacts(contacts)
    _apply_module_options()
    update_rigid = _update_rigid_history
    _update_rigid_history = True
    _self_contact_mode_this_step, _self_contact_freq_this_step = _resolve_self_contact_schedule()
    _rigid_mode_this_step = SolverBase.CollisionFrequencyType.NONE
    _rigid_freq_this_step = 1
    if collision_pipeline is not None:
        rigid_slot = SolverBase.CollisionSlot.RIGID
        _rigid_mode_this_step = _resolved_collision_frequency_type(rigid_slot)
        _rigid_freq_this_step = _collision_frequency[rigid_slot]
    _validate_dat_collision_schedules()
    if _pre_initialization_detection(state_in, dt):
        update_rigid = True
    if control is None:
        control = model.control(clone_variables=False)

    _initialize_rigid_bodies(state_in, control, contacts, dt, update_rigid)
    _initialize_particles(state_in, state_out, contacts, dt)
    if model.attachment_particle_body_count > 0:
        _initialize_particle_body_attachments(state_in, dt)
    rigid_due, soft_due = _collision_detection_due((SolverBase.CollisionFrequencyType.PRE_POST_INIT,))
    _mid_step_detection(state_in, state_out, contacts, dt,
        rigid_due=rigid_due, soft_due=soft_due, preserve_history=rigid_contact_history)

    for iter_num in range(iterations):
        rigid_due = collision_pipeline is not None and _rigid_collision_is_due(iter_num)
        soft_due = particle_enable_self_contact and _self_contact_is_due(iter_num)
        _mid_step_detection(state_in, state_out, contacts, dt,
            rigid_due=rigid_due, soft_due=soft_due, preserve_history=True)
        first = iter_num == 0
        if first:
            _begin_iterations(state_in, contacts, dt)
        _evaluate_forces(state_in, state_out, control, contacts, dt)
        if rigid_optimizer is not None:
            body_update = rigid_optimizer.iterate(_data, first)
            filter_body_update(...)                   # store in _body_update
        if particle_optimizer is not None:
            displacement = particle_optimizer.iterate(_data, first)
            filter_particle_update(...)               # store in _particle_update
        if rigid_optimizer is not None:
            apply_body_update(...)                    # translate the center of mass and rotate
            applied = the filtered update after optional rigid truncation
        if particle_optimizer is not None:
            save the particle positions
            add_particle_update(...)
            _penetration_free_truncation(state_in, contacts)
            particle_position_change(...)             # write _particle_applied
        if rigid_optimizer is not None:
            rigid_optimizer.commit(applied)
        if particle_optimizer is not None:
            particle_optimizer.commit(_particle_applied)
            copy state_in.particle_q into state_out.particle_q

    if observables is not None and observables.is_requested(SolverBase.ObservableKind.CONTACT_F):
        _export_contact_forces(state_in, state_out, contacts, dt, observables.contact_f)
    _snapshot_rigid_contact_history(contacts)
    _finalize_rigid_bodies(state_in, state_out, dt)
    _finalize_particles(state_out, dt)
```

`_begin_iterations` refreshes the step views and calls `initialize` on each
active optimizer once. Apply filtered changes directly without line search.
Use `_rigid_penetration_free_truncation(state_in, contacts)` when rigid-soft
DAT is enabled. Accumulate particle changes in `particle_displacements`.
Both commits see
both position writes. See [applied updates](force-optimizer.md#27-commit-and-reset).

`_finalize_rigid_bodies` updates adaptive predictor scales before velocity
finalization, including the particle scale in cloth-only scenes. With zero
iterations, the optimizer calls and particle position copy do not run.
`_finalize_particles` reads `state_out.particle_q` to compute velocities
(`solvers/vbd/solver_vbd.py:5352-5365`). Use a positive count for particle steps.

## 1.7 Collision schedules and outputs

Use `SolverBase.CollisionSlot.RIGID` for shape contacts and
`SolverBase.CollisionSlot.SOFT_SELF_CONTACT` for particle self-contact.
Set the mappings at construction or pass `collision_frequency` and
`collision_frequency_type` by keyword to `solver.set_collision_frequency()`
between steps. Use a positive integer frequency for each slot. Recapture
after a schedule change (`solvers/solver.py:547-572, 674-705`).

| `SolverBase.CollisionFrequencyType` | Detection times |
| --- | --- |
| `NONE` | No solver-driven detection for this slot. |
| `PRE_INIT` | Before prediction. |
| `PRE_POST_INIT` | Before and after prediction. |
| `ITERATIONS` | Before prediction, then before rounds k, 2k, … for frequency k ≥ 1. |
| `AUTO` | An owned rigid pipeline uses `PRE_INIT`, or `PRE_POST_INIT` with rigid-soft DAT. Enabled self-contact uses `PRE_POST_INIT`. |

An active rigid slot requires a solver-owned pipeline. For rigid `ITERATIONS`,
construct `newton.CollisionPipeline(model, contact_matching="latest")` or
select `"sticky"` for matching (`solvers/solver.py:698-724`).

Rigid-soft Divide and Truncate (DAT) requires an active rigid slot. Particle
self-contact requires an active self-contact slot. If both run, match the resolved modes
and, for `ITERATIONS`, the frequencies
(`solvers/vbd/solver_vbd.py:5419-5441, 5537-5558`).
Reject body-pair-reduced contact buffers. Evaluate forces even on rounds
when detection is skipped.

Allocate the requested fields with `solver.observables(kinds)`. It accepts
`contacts` and `requires_grad` as keyword-only arguments, both defaulting to
`None` (`solvers/solver.py:772-806, 886-909`).
`observables.contact_f` holds rigid records followed by soft records, sized
by the two contact capacities. A rigid record reports the wrench on body 0.
A soft record reports the wrench on the contacted shape's body. Moments use
the body center of mass or the world origin for a static shape.

## 1.8 Reset and model changes

```python
def reset(
    self,
    state: newton.State,
    world_mask: wp.array[wp.bool] | None = None,
    flags: newton.StateFlags | int | None = None,
) -> None: ...
def notify_model_changed(self, flags: newton.ModelFlags | int) -> None: ...
```

- Delegate state reset to `SolverVBD.reset`. Normalize the world mask and reset
  optimizer histories and predictor scales for the selected worlds. `flags=0`
  preserves the state arrays. A mask has `model.world_count + 1` entries.
  Its last entry selects the global world. After a discontinuous reset, call
  `pipeline.reset_contact_matching(world_mask)` on a matching pipeline and
  regenerate caller-managed contacts (`solvers/vbd/solver_vbd.py:3103-3130`).
- Call `SolverVBD.notify_model_changed` before rebinding both active optimizers.
  Warm up again outside capture. Run Torch inference on the Warp stream
  with `GraphedWork` and `use_cuda_graph=False`. The caller captures the step
  on CUDA after warm-up. CPU graph capture raises `RuntimeError`.
