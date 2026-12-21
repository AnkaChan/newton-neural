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

For a particle contact force f at point p, add −f to the body and
`(p − center_of_mass) × (−f)` to its torque. For a face contact, distribute f
to the face vertices using barycentric weights. The weights sum to one.
Two networks can thus respond to one contact without sharing graph edges.

## 2.3 Calls within a round

```
SolverNeDO._evaluate_forces(
    state_in: newton.State,              # current positions and poses
    state_out: newton.State,             # may contain externally advanced poses
    control: newton.Control,             # resolved joint targets
    contacts: newton.Contacts | None,    # None skips contact records
    dt: float,                           # seconds
)

NeuralDynamicsOptimizer.iterate(
    data: NeDOStateData,                 # shared views for this solver
    clear_history: bool,                 # first round invokes the trained policy
)

NeuralDynamicsOptimizer.commit(
    applied: torch.Tensor,               # filtered and truncated world-space change
)
```

The solver resolves controls and contact detection before the force pass.
A missing contact array still permits particle self-contact
when enabled. Body-particle contacts use the [pose owner](refactor.md#14-optimizer-selection)
selected at construction.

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
Normalize translation and rotation gradients separately per object. Transport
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

Read history length and input width from the checkpoint. Validate feature
widths, output sizes and group scales when loading the network.

## 2.6 Pseudo code

```
_evaluate_forces(state_in, state_out, control, contacts, dt):
    if particle optimizer is active:
        _evaluate_particle_forces(...)                # overwrite with inertia, add element forces
    if rigid optimizer is active:
        _evaluate_body_forces(...)                    # overwrite with inertia, add joint loads
    _evaluate_interaction_forces(...)                 # add to initialized buffers
    if particle optimizer is active:
        mask_kinematic_particle_forces(...)
    if rigid optimizer is active:
        mask_kinematic_body_forces(...)

_evaluate_interaction_forces(...):
    if particles and attachments are active:
        accumulate_attachment_force(...)              # use the step penalty for hard attachments
    _evaluate_contact_forces(...)                     # body-particle, self, body-body

NeDORigid.iterate(data, clear_history):
    if clear_history:
        _start_step()                                 # apply history policy and bound carried scales
    transport_rigid_history(...)                      # rotate stored vectors
    reset peak and scaled squares
    evaluate_rigid_gradient(...)                      # negate and rotate force and torque
    accumulate_scaled_squares(...)                    # separate translation and rotation
    evaluate_rigid_features(...)
    direction = _network()
    evaluate_rigid_update(direction, ...)             # scale and rotate into world coordinates
    return _proposed

NeDODeformable.iterate(data, clear_history):
    if clear_history:
        _apply_history_option()
    reset peak and scaled squares
    evaluate_particle_gradient(...)                   # negate world forces
    accumulate_scaled_squares(...)                    # one value per group
    fit_frames(...)                                   # use current particle positions
    evaluate_particle_features(...)
    direction = _network()
    evaluate_particle_update(direction, ...)          # scale and rotate into world coordinates
    return _proposed
```

## 2.7 Commit and reset

After [both updates](refactor.md#16-pseudo-code), each optimizer converts its
applied change to the history representation defined above. The history writer
stores the gradient and converted update, shifts the history window and records
the group scales. A nonfinite value resets the affected group.

On the first round, `clear_history=True` selects the configured step-start policy
for vectors and scales. An explicit `reset(world_mask)` clears the selected worlds.
Independent solvers own separate history even when they load identical weights.

## 2.8 Review guide

The [verification plan](plan.md#3-verification) covers contact balance, frame
transformations, truncated steps and isolation of optimizer state.
