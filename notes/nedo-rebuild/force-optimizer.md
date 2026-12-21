# From forces to learned updates

Review draft for the [shared iteration](refactor.md#16-pseudo-code).
The references are newton-neural at `a0099d8` and Newton 1.8.0.
The [CPU checks](inputs/force-probe.md) use the packaged weights.
S21 and S22 are settled for phase one. No implementation has changed.

## 2.1 Intent

The solver evaluates the forces once at the current positions. This includes the
inertial terms of the implicit step. Both optimizers read that same evaluation
before the solver moves anything (`solver_nedo.py:576-611, 717-735`).

Keep force assembly in `SolverNeDO`. It calls each active optimizer through
`NeuralDynamicsOptimizer` (`nedo/optimizer.py:59-104`). Keep the existing split
between the packaged optimizers and their shared parent.

| Class | Responsibility |
| --- | --- |
| `LearnedOptimizer` | Load checkpoints, allocate buffers, run inference, store history and reset selected worlds (`nedo/learned.py:71-111, 126-178, 202-255, 280-305`). |
| `NeDORigid` | Implement `iterate` and `commit` with body frames, separate translation and rotation scales, and applied directions (`nedo/rigid.py:167-227`). |
| `NeDODeformable` | Implement `iterate` and `commit` with fitted particle frames and applied world displacements (`nedo/deformable.py:213-265`). |

Each instance owns its weights, buffers, scales and history. The shared parent
provides helper methods. The concrete optimizer determines their call order.

## 2.2 Old and new

| Component | Today | Phase one |
| --- | --- | --- |
| Forces | One routine initializes inertia, adds other forces and masks kinematic rows (`solver_nedo.py:717-929`). | Split the routine into particle, body and interaction calculations with the same order and buffers. |
| Contact | One kernel writes both reactions (`nedo/kernels.py:794-805`). | Keep one evaluation per contact. Preserve the existing self-contact and body-body passes. |
| Attachments | VBD updates a multiplier after every round. NeDO reads only the penalty and attachment geometry (`solvers/vbd/solver_vbd.py:3004-3020`, `nedo/kernels.py:1379-1432`). | Keep the step-start penalty calculation. Omit the per-round multiplier update (S21). |
| Network execution | Both subclasses call `LearnedOptimizer._network` (`nedo/learned.py:154-178`). | Keep the same deployment code, separate graphs, parameters and buffers. |
| History | Both call `_store_history` with different quantities (`nedo/rigid.py:212-227`, `nedo/deformable.py:257-265`). | Keep the conversion in each subclass. Share storage, group reset and finite checks. |

## 2.3 Argument list

Keep the existing internal calls (`solver_nedo.py:717-724`, `nedo/optimizer.py:78-104`).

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
(`solver_nedo.py:1004-1053`). Keep the existing external rigid pose selection
for body-particle contacts (`solver_nedo.py:931-943`).

## 2.4 Input types

Keep `NeDOStateData` unchanged. B counts bodies and P counts particles.
These are the views the packaged optimizers bind during initialization
(`nedo/rigid.py:161-165`, `nedo/deformable.py:208-211`).

| Member | dtype and shape | Source | Meaning |
| --- | --- | --- | --- |
| `body_q` | float32 [B, 7] | `nedo/optimizer.py:44-49` | Current pose of the body origin |
| `body_forces`, `body_torques` | float32 [B, 3] each | `nedo/optimizer.py:50-54` | World force and torque about the center of mass |
| `particle_q`, `particle_forces` | float32 [P, 3] each | `nedo/optimizer.py:36-43` | World position and force |

For one particle at position x with inertial target y, the solver writes
`m (y - x) / dt²` first. It adds elasticity, damping, attachments and contact.
It then masks kinematic rows. The particle optimizer takes the negative of that
sum as the gradient (`nedo/kernels.py:45-59`, `nedo/optimizer_kernels.py:296-311`).

For an attachment, let C be the offset from its anchor to the particle.
Let C₀ be the offset at the start of the time step. A finite spring contributes
`−k C − kd (C − C₀) / dt` to the particle. For a hard attachment use `−ρ C`
with ρ computed once per step. Apply the opposite force and its moment to
the dynamic body (`nedo/kernels.py:1400-1432`). Neither case uses a multiplier.

For bodies, evaluate translation at the center of mass and use the orientation
error for the inertial torque. Add joint and interaction loads before masking.
The optimizer rotates the negated force and torque into the current body frame
(`nedo/kernels.py:183-216`, `nedo/optimizer_kernels.py:180-201`).
Keep all feature normalization inside the optimizer.

## 2.5 Data structures

`LearnedOptimizer` owns its graph, checkpoint, features and history
(`nedo/learned.py:90-111, 202-255`). Each instance has its own groups.
G counts scale groups in the corresponding instance. Shapes below use the
[packaged checkpoints](plan.md#1-freeze-the-numerical-reference).

| Rigid attribute | dtype and shape | Meaning |
| --- | --- | --- |
| `_features` | float32 [B, 42] | 6 current gradient entries and three pairs of 6 gradients and 6 directions |
| `last_gradient`, `last_update` | float32 [B, 6] each | Gradient and applied direction in the body frame used for the proposal |
| `log_scale` | float32 [G, 2] | Separate translation and rotation scales in log units |
| `_proposed` | float32 [B, 6] | Center of mass displacement in meters and rotation vector in radians |

At bind time, build edges from enabled non-free joints with two body endpoints.
Normalize translation and rotation gradients separately per object. Transport
stored vectors to the current body frame before packing features
(`nedo/rigid.py:102-149, 167-210`, `nedo/optimizer_kernels.py:158-178, 204-241`).
If a proposal survives unchanged, retain its original network direction.
Otherwise rotate the applied change back to the proposal frame and divide by
the corresponding scale (`nedo/optimizer_kernels.py:268-292`).

| Particle attribute | dtype and shape | Meaning |
| --- | --- | --- |
| `_features` | float32 [P, 22] | 3 current gradient entries, three pairs of 3 gradients and 3 displacements, and one gradient magnitude feature |
| `last_gradient`, `last_update` | float32 [P, 3] each | World gradient and applied world displacement in meters for the update |
| `log_scale` | float32 [G, 1] | Displacement scale in log units |
| `_proposed` | float32 [P, 3] | World displacement in meters |

Build mesh edges and rest frames at bind time. Fit current frames every round.
Project world history into those frames when packing features. Divide historical
displacements by the current group scale. Preserve the optional log gradient
magnitude input (`nedo/deformable.py:150-206, 213-265`, `nedo/optimizer_kernels.py:324-366`).

Read history length and input width from the checkpoint. Preserve the existing
settings checks (`nedo/rigid.py:85-100`, `nedo/deformable.py:133-148`).
Contact transfers forces between the two graphs. Each network retains its trained edges.

## 2.6 Pseudo code

```
_evaluate_forces(state_in, state_out, control, contacts, dt):  # solver_nedo.py:717-929
    if particle optimizer is active:
        _evaluate_particle_forces(...)                # overwrite with inertia, add element forces
    if rigid optimizer is active:
        _evaluate_body_forces(...)                    # overwrite with inertia, add joint loads
    _evaluate_interaction_forces(...)                 # add to initialized buffers
    if particle optimizer is active:
        mask_kinematic_particle_forces(...)
    if rigid optimizer is active:
        mask_kinematic_body_forces(...)

_evaluate_interaction_forces(...):                    # solver_nedo.py:884-910, 1004-1053
    if particles and attachments are active:
        accumulate_attachment_force(...)              # use the step penalty for hard attachments
    _evaluate_contact_forces(...)                     # body-particle, self, body-body

NeDORigid.iterate(data, clear_history):               # nedo/rigid.py:167-210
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

NeDODeformable.iterate(data, clear_history):          # nedo/deformable.py:213-255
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

The three force helpers are proposed private methods on `SolverNeDO`.
The other calls exist in `solver_nedo.py:717-929, 1004-1053`,
`nedo/rigid.py:151-227` and `nedo/deformable.py:197-265`.
The solver [applies both updates and commits them](refactor.md#16-pseudo-code).
Each subclass converts its own applied change before calling the shared history
writer (`nedo/learned.py:280-303`).

## 2.7 Forks

| Fork | Switch | Options | Ablation entry |
| --- | --- | --- | --- |
| S21. Attachments | closed | Keep the penalty law and omit the per-round multiplier update | [Attachment probe](inputs/force-probe.md) |
| S22. Optimizer internals | closed, A | Keep separate `iterate` methods and share utilities in `LearnedOptimizer` | Compare features, proposed changes and committed history |

## 2.8 Open questions for the reviewer

The [phase-one review](decisions.md#active-review) has settled both questions in this chapter.
