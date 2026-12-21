# SolverNeDO

`SolverNeDO.step()` advances maximal rigid bodies and deformable particles by
one time step. It runs one iteration loop for the whole scene. In each round,
every active optimizer reads the same configuration before any position changes.

[Step pseudocode](#16-pseudo-code) · [Forces and optimizers](force-optimizer.md) · [Implementation plan](plan.md)

## 1.1 Public interface

`SolverNeDO(SolverVBD)` implements Newton's `SolverBase.step` contract
(`solvers/solver.py:1162-1185`).

```python
solver = SolverNeDO(model, iterations=10)
solver.step(state_in, state_out, control, contacts, dt)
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

- `state_in` supplies the initial conditions. Its position arrays serve as
  working memory. Save the start values needed for damping, friction and velocities.
- `state_out` receives the final poses, positions and velocities.
- `control=None` selects the model controls. A solver-owned collision pipeline
  supplies its own contacts. Otherwise the caller can supply a contact array.
  With neither source, particle self-contact can still run.
- `dt` is the step duration in seconds. A request for `CONTACT_F` returns the
  wrench for each contact at the final configuration.

## 1.2 Responsibilities

| Owner | Responsibility |
| --- | --- |
| `SolverNeDO` | Schedule detection, predict motion, evaluate forces, apply updates, report applied changes and finalize the step. |
| Newton VBD methods | Provide model attributes, collision queries, inertial prediction, penetration checks and velocity calculations. |
| `NeuralDynamicsOptimizer` | Define the calls for binding, initialization, proposals, history updates and reset. |
| `NeDORigid` | Propose a translation of the center of mass and a rotation for each body. |
| `NeDODeformable` | Propose a displacement for each particle. |

For a box touching cloth, one contact evaluation supplies the particle force
and the reaction on the box. Both networks finish their proposals before the
solver moves the box. The next force evaluation sees both updated positions.

## 1.3 Construction

Core constructor arguments follow. The model supplies topology and material data.

```
SolverNeDO(
    model: newton.Model,                                       # finalized Newton model
    *,
    iterations: int = 10,                                      # rounds per time step
    integrate_with_external_rigid_solver: bool = False,         # caller supplies body motion
    initialization: str = "inertia-adaptive",                  # predictor
    contact_penalty: str = "cubic",                            # contact law
    particle_optimizer: NeuralDynamicsOptimizer | None = None,  # default NeDODeformable
    particle_enable_self_contact: bool = False,
    particle_self_contact_detector: str = "bvh",
    rigid_optimizer: NeuralDynamicsOptimizer | None = None,     # default NeDORigid
    rigid_soft_enable_dat: bool = False,                       # body truncation against particles
    collision_pipeline: newton.CollisionPipeline | None = None,
    precision: Precision | str | None = None,                  # TF32 on CUDA, FP32 on CPU
    compile: bool | None = None,                               # enabled by default on CUDA
)
```

`SolverNeDO.register_custom_attributes(builder)` registers optional VBD attributes
before the model is built. Use explicit overrides first, then model values, then
Newton defaults (`solvers/vbd/solver_vbd.py:803-817, 2531-2553`).
Reject missing required inputs and unsupported tendon models at construction.

## 1.4 Optimizer selection

The constructor argument determines the role. A custom optimizer can derive
directly from `NeuralDynamicsOptimizer`. Validate its type before binding it.
Load weights and allocate history only for active optimizers.

| Scene | Rigid optimizer | Particle optimizer |
| --- | --- | --- |
| Rigid chain | Active | Inactive |
| Cloth | Inactive | Active |
| Box and cloth | Active | Active |
| Externally driven bodies and cloth | Inactive | Active |

When a caller supplies body motion, body-particle contact uses the supplied end
pose in `state_out` and the start pose in `state_in`. NeDO writes particle motion only.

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
step scales and history. Reset selected worlds independently. Rebind affected
optimizers when the model changes.

## 1.6 Pseudo code

```
SolverNeDO.step(state_in, state_out, control, contacts, dt, *, observables=None):
    resolve contacts and controls, validate observables
    resolve and validate collision schedules
    run scheduled detection before prediction
    save step-start data and predict body poses and particle positions
    if particle-body attachments exist:
        compute attachment penalties
    run scheduled detection after prediction

    for k in range(iterations):
        run scheduled rigid and particle self-contact detection
        if k == 0:
            bind step views to data
            for optimizer in active optimizers:
                optimizer.initialize(data)

        _evaluate_forces(state_in, state_out, control, contacts, dt)
        _propose_updates(data, first=(k == 0))
        _apply_updates()
        _commit_updates()
        if particles are active:
            copy particle positions to state_out

    if contact forces were requested:
        export contact wrenches at the final positions
    update predictor scales using step-start velocities
    finalize body and particle state in state_out

_propose_updates(data, first):
    if rigid optimizer is active:
        body_update = rigid_optimizer.iterate(data, clear_history=first)
        filter and store body_update
    if particle optimizer is active:
        particle_update = particle_optimizer.iterate(data, clear_history=first)
        filter and store particle_update

_apply_updates():
    if rigid optimizer is active:
        apply the body update and record the change after optional truncation
    if particle optimizer is active:
        apply the particle update and record the displacement after truncation

_commit_updates():
    if rigid optimizer is active:
        rigid_optimizer.commit(applied_body)
    if particle optimizer is active:
        particle_optimizer.commit(applied_particle)
```

## 1.7 Iteration rules

- Evaluate forces once per round, including rounds without collision detection.
- Filter nonfinite and kinematic updates. Apply the remaining changes directly
  with the configured penetration checks. There is no line search.
- Commit once per active optimizer per round, even when the applied change is zero.
  Each commit sees the results of both position updates.
- With zero rounds, perform setup and finalization without calling the optimizers.
- On CUDA, run Torch inference on the Warp stream. Support caller-managed graph
  capture after warm-up. Prepare all persistent buffers before capture.

## 1.8 Review guide

Review the [force calculations and optimizer methods](force-optimizer.md#26-pseudo-code)
next. The [plan](plan.md) defines the acceptance checks for each scene.
