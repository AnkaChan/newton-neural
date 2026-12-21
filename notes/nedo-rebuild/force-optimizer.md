# Forces and optimizer updates

In each round of [`SolverNeDO.step()`](refactor.md#16-pseudo-code), the solver
evaluates the negative gradient of the implicit step in world coordinates.
Each optimizer converts its part of that gradient into a proposed change.

## 2.1 Responsibilities

| Class | Responsibility |
| --- | --- |
| `SolverNeDO` | Assemble all forces and torques, apply the proposals and report the changes that reached the state. |
| `NeuralDynamicsOptimizer` | Define `bind`, `initialize`, `iterate`, `commit` and `reset`. |
| `LearnedOptimizer` | Load weights, allocate buffers, run inference, store history and reset selected worlds. |
| `NeDORigid` | Implement `iterate` and `commit` using body frames, separate translation and rotation scales, and applied directions. |
| `NeDODeformable` | Implement `iterate` and `commit` using fitted particle frames and applied world displacements. |

Both packaged optimizers inherit `LearnedOptimizer`, which derives from
`NeuralDynamicsOptimizer`. They share code. Each instance owns its weights,
graph, buffers, scales and history.

## 2.2 Force assembly

Each round starts with the inertial force at the current configuration.
The inertia kernels overwrite their output rows. Subsequent kernels add
their contributions. Each interaction reads one configuration and writes
the loads on all participating dynamic nodes.

| Order | Contribution | Destination |
| --- | --- | --- |
| 1 | Particle inertia, membrane, bending, tetrahedral elasticity and springs | Particle forces |
| 2 | Body inertia, joint constraints, drives, limits and damping | Body forces and torques |
| 3 | Particle-body attachments | Both sides |
| 4 | Body-particle contact, self-contact and body-body contact | Participating sides |
| 5 | Zero kinematic rows | All active force and torque arrays |

For a particle contact force f at point x, add −f to the body and
`(x − center_of_mass) × (−f)` to its torque. For a face contact, distribute f
to the face vertices using barycentric weights. The weights sum to one.
Body-body contact uses the quadratic penalty. For particle contacts with
penetration p, stiffness k and band width r, the elastic normal load is
`k p² / r` for `"cubic"` and `k p` for `"quadratic"`.

## 2.3 Calls within a round

`NeuralDynamicsOptimizer` defines the following methods. Only `iterate` requires
a custom implementation. `NeDOStateData` is the solver's internal view of the
step. The solver creates it and passes it to the optimizer.

```python
def bind(self, solver: SolverNeDO) -> None: ...
def initialize(self, data: NeDOStateData) -> None: ...
def iterate(self, data: NeDOStateData, clear_history: bool) -> torch.Tensor: ...
def commit(self, applied: torch.Tensor) -> None: ...
def reset(self, world_mask: wp.array[wp.bool] | None) -> None: ...
```

The packaged `NeDORigid` and `NeDODeformable` classes share this constructor.

```python
def __init__(
    self,
    *,
    checkpoint: str | os.PathLike[str] | None = None,
    scale_by: str | None = None,
    history_at_step_start: str | None = None,
) -> None: ...
```

- `checkpoint=None` selects the packaged weights for the class.
- `scale_by` accepts `"world"` (default) or `"articulation"` for rigid bodies,
  and `"object"` (default) or `"world"` for particles.
- `history_at_step_start` defaults to `"carry"` for both. `"clear"` resets
  vectors and scales. `"keep_scale"` clears only vectors. `"reset_scale"`
  restores only the starting scales.

Call `bind(solver)` on construction and after a model change. Call
`initialize(data)` before the first force pass. Call `iterate` and `commit`
once per active optimizer per round. Each update is a world-space float32
tensor with shape [B, 6] for bodies or [P, 3] for particles. The solver stages
each result before the next call can overwrite its buffer. The solver calls
`_evaluate_forces(state_in, state_out, control, contacts, dt)` once per round
after resolving any missing control.

## 2.4 Input types

The optimizers read [`NeDOStateData`](refactor.md#15-step-data-and-persistent-state).
B counts bodies and P counts particles.

| Member | dtype and shape | Meaning |
| --- | --- | --- |
| `body_q` | float32 [B, 7] | Current pose of the body origin |
| `body_forces`, `body_torques` | float32 [B, 3] each | World force and torque about the center of mass |
| `particle_q`, `particle_forces` | float32 [P, 3] each | World position and force |

For one particle at position x with inertial target y, the solver writes
`m (y - x) / dt²` first. It adds elasticity, damping, attachments and contact.
It then masks kinematic rows. The particle optimizer takes the negative of that
sum as the gradient.

For an attachment, let C be the offset from its anchor to the particle.
Let C₀ be the offset at the start of the time step. A finite spring contributes
`−k C − kd (C − C₀) / dt` to the particle. For a hard attachment use `−ρ C`
with ρ computed once per step. Apply the opposite force and its moment to
the dynamic body. Neither case uses a multiplier.

For bodies, evaluate translation at the center of mass and use the orientation
error for the inertial torque. Add joint and interaction loads before masking.
The optimizer rotates the negated force and torque into the current body frame.
Each optimizer normalizes its own features.

## 2.5 Data structures

`LearnedOptimizer` owns its graph, checkpoint, features and history. Each instance has its own groups.
G counts scale groups in the corresponding instance. Shapes below use the
[packaged checkpoints](plan.md#1-models-and-checkpoints).

| Rigid attribute | dtype and shape | Meaning |
| --- | --- | --- |
| `_features` | float32 [B, 42] | 6 current gradient entries and three pairs of 6 gradients and 6 directions |
| `last_gradient`, `last_update` | float32 [B, 6] each | Gradient and applied direction in the body frame used for the proposal |
| `log_scale` | float32 [G, 2] | Separate translation and rotation scales in log units |
| `_proposed` | float32 [B, 6] | Center of mass displacement in meters and rotation vector in radians |

At bind time, build edges from enabled non-free joints with two body endpoints.
Normalize translation and rotation gradients separately per articulation.
Each body outside an articulation forms its own object. Transport
stored vectors to the current body frame before packing features.
If the solver applies the full proposal, store the network direction directly.
Otherwise rotate the applied change back to the proposal frame and divide by
the corresponding scale.

| Particle attribute | dtype and shape | Meaning |
| --- | --- | --- |
| `_features` | float32 [P, 22] | 3 current gradient entries, three pairs of 3 gradients and 3 displacements, and one gradient magnitude feature |
| `last_gradient`, `last_update` | float32 [P, 3] each | World gradient (N) and applied world displacement (m) |
| `log_scale` | float32 [G, 1] | Displacement scale in log units |
| `_proposed` | float32 [P, 3] | World displacement in meters |

Build mesh edges and rest frames at bind time. Fit current frames every round.
Project world history into those frames when packing features. Divide stored
displacements by the current group scale. Include the log gradient magnitude
when the checkpoint requests it.

Read the history length and input width from the checkpoint. Validate the
network settings on load. The first deployed inference checks the direction
and change in log scale against eager FP32. Run it outside graph capture.

## 2.6 Pseudo code

The solver uses one force pass. Each kernel runs over its own element or
contact type. Skip empty launches. `_evaluate_contact_forces` processes
body-particle, self-contact and body-body forces in that order. Self-contact
depends on its detector and can run without a contact buffer.

```
_evaluate_forces(state_in, state_out, control, contacts, dt):
    if particle_optimizer is not None:
        evaluate_particle_inertia_force(...)       # overwrite particle_forces
        accumulate_triangle_force(...)
        accumulate_bending_force(...)
        accumulate_tet_force(...)
        accumulate_spring_force(...)
    if rigid_optimizer is not None:
        evaluate_body_inertia_force(...)           # overwrite body_forces and body_torques
        accumulate_joint_force(...)
        accumulate_distance_joint_force(...)
    if model.attachment_particle_body_count and particle_optimizer is not None:
        accumulate_attachment_force(...)
    _evaluate_contact_forces(state_in, state_out, contacts, dt)
    if particle_optimizer is not None:
        mask_kinematic_particle_forces(...)
    if rigid_optimizer is not None:
        mask_kinematic_body_forces(...)

NeDORigid.iterate(data, clear_history):
    if clear_history:
        _start_step()                                 # apply history policy and bound carried scales
    transport_rigid_history(...)                      # rotate stored vectors
    _peak.zero_()
    _scaled_squares.zero_()
    evaluate_rigid_gradient(...)                      # negate and rotate force and torque
    accumulate_scaled_squares(...)                    # separate translation and rotation
    evaluate_rigid_features(...)
    direction = _network()
    evaluate_rigid_update(...)                        # use direction and the two group scales
    return _proposed

NeDODeformable.iterate(data, clear_history):
    if clear_history:
        _apply_history_option()
    _peak.zero_()
    _scaled_squares.zero_()
    evaluate_particle_gradient(...)                   # negate world forces
    accumulate_scaled_squares(...)                    # one value per group
    fit_frames(_wp_particle_q)                         # use current particle positions
    evaluate_particle_features(...)
    direction = _network()
    evaluate_particle_update(...)                     # use direction, scale and fitted frames
    return _proposed
```

## 2.7 Commit and reset

Use `filter_body_update` and `filter_particle_update` to zero kinematic and
nonfinite rows. Apply translations about the center of mass with
`apply_body_update`. If rigid truncation is active, use `body_pose_change`
for shortened rows and `keep_update_without_truncation` for full steps.
Use `add_particle_update` before particle truncation and
`particle_position_change` afterwards.

After [both updates](refactor.md#16-pseudo-code), each optimizer converts its
applied change to the history representation defined above. The history writer
stores the gradient and converted update, shifts the history window and records
the group scales. A nonfinite value resets the affected group.

On the first round, `clear_history=True` selects the configured step-start policy
for vectors and scales. The solver passes the normalized mask to `optimizer.reset(world_mask)`.
Independent solvers own separate history even when they load identical weights.

## 2.8 Review guide

The [verification plan](plan.md#3-verification) covers contact balance, frame
transformations, truncated steps and isolation of optimizer state.
