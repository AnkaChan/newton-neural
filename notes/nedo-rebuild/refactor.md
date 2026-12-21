# SolverNeDO design for maximal bodies and particles

Review draft, 2026-12-21. This chapter covers the first rebuild only.
See the [iteration example](iteration.md), [plan](plan.md) and [review log](decisions.md).
The [source review](inputs/solver-review.md) pins newton-neural at `a0099d8` and Newton at 1.8.0.

## 1.1 Intent

Build one `SolverNeDO` around one rule. Every active optimizer proposes its update from
the same positions and forces before the solver moves anything.
Use maximal coordinates for every rigid body. Run the particle optimizer every round
when particles are present, including in scenes with no rigid bodies.

Keep the trained objectives, features, weights and history conventions.
The solver computes forces, applies changes and reports what moved.
Each optimizer knows how to use that information with its own network.
See [ADR 0001](../../docs/adr/0001-preserve-nedo-objectives.md).

## 1.2 Old and new

The reference already exports both optimizers and one solver (`newton_neural/nedo.py:4-24`).
Use it as a numerical reference for a fresh implementation of the iteration.

| Component | Today | Rebuild |
| --- | --- | --- |
| Step | `_advance` calls the inherited step (`solver_nedo.py:357-371`). | Keep the Newton loop, collision schedule and finalization. |
| Proposals | The rigid hook evaluates forces and calls both optimizers (`solver_nedo.py:568-611`). | Give one private method, `_propose_updates`, responsibility for both proposals. Call it even for cloth alone. |
| Application | Two hooks update poses and particles in order (`solver_nedo.py:613-669`). | Each hook consumes one staged update and commits its result. |
| Custom optimizers | Binding checks the base class (`solver_nedo.py:314-328`). | Check the optimizer's class flag against its argument before binding. |

## 1.3 Argument list

Constructor excerpt. Keep the remaining detector, contact, joint and collision options
in their existing order (`solver_nedo.py:127-159`).

```
SolverNeDO(
    model: newton.Model,                                       # finalized Newton model
    *,                                                         # keyword only
    iterations: int = 10,                                      # shared rounds per time step
    initialization: str = "inertia-adaptive",                  # predictor
    contact_penalty: str = "cubic",                            # contact law
    particle_optimizer: NeuralDynamicsOptimizer | None = None,  # NeDODeformable when needed
    rigid_optimizer: NeuralDynamicsOptimizer | None = None,     # NeDORigid when needed
    rigid_soft_enable_dat: bool = False,                       # optional body truncation
    precision: Precision | str | None = None,                  # existing precision policy
    compile: bool | None = None,                               # existing compilation policy
)
```

Keep optional VBD registration through `SolverNeDO.register_custom_attributes(builder)`.
Use Newton defaults for missing optional fields and preserve explicit overrides
(`solvers/vbd/solver_vbd.py:803-817, 2531-2553`). Reject missing required data.
There is no joint coordinate argument or second iteration count.

## 1.4 Input types

Every optimizer inherits `NeuralDynamicsOptimizer`, directly or through `LearnedOptimizer`
(`nedo/optimizer.py:59-104`, `nedo/learned.py:46`).
Keep the agreed `formulation` class flag for validation. The values below are proposed.

| Argument | Expected flag | Packaged optimizer | Output in world coordinates |
| --- | --- | --- | --- |
| `rigid_optimizer` | `"maximal"` | `NeDORigid` | [B, 6] center of mass translation (m) and rotation vector (rad) |
| `particle_optimizer` | `"deformable"` | `NeDODeformable` | [P, 3] displacement (m) |

Custom optimizers must declare or inherit the flag. Reject missing, unknown or misplaced
flags at construction. This changes the contract for existing custom optimizers.
Keep defaults for omitted arguments. Bind and load weights only for active optimizers
(`solver_nedo.py:286-287, 314-328`). When an external solver owns rigid motion, NeDO
still advances active particles (`test_nedo.py:1441-1458`).

## 1.5 Shared step data and persistent state

Use one `NeDOStateData` per solver. Its tensors view solver or Newton state memory.
B counts bodies and P counts particles. Unused tensor fields stay empty.
The solver refreshes these views before the first proposal (`nedo/optimizer.py:24-57`,
`solver_nedo.py:549-566`).

| Attribute | dtype and shape | Meaning |
| --- | --- | --- |
| `dt`, `contacts` | float, optional Newton contacts | Step duration in seconds and contact records |
| `body_q_prev`, `body_inertia_q`, `body_q` | float32 [B, 7] each | Start, target and current pose of the body origin |
| `body_forces`, `body_torques` | float32 [B, 3] each | World force and torque about the center of mass |
| `particle_q_prev`, `particle_inertia`, `particle_q` | float32 [P, 3] each | Start, target and current particle position |
| `particle_forces` | float32 [P, 3] | Negative position gradient |

Keep separate storage for pending changes and history. Never use a pending change
as the next history entry until the solver has applied it.

| Attribute | dtype and shape | Meaning |
| --- | --- | --- |
| `_body_update`, `_particle_update` | float32 [B, 6], [P, 3] | Filtered proposals owned by the solver (`solver_nedo.py:584-611`) |
| `last_gradient`, `last_update` | float32 [B, 6] or [P, 3] | Each optimizer's own history (`nedo/learned.py:223-239`) |
| Adaptive scales | float32 [B] or [P] | Predictor state owned by the solver (`solver_nedo.py:671-714`) |

Preserve rigid history transport and direction scaling (`nedo/rigid.py:167-174, 212-227`).
Commit the actual particle displacement after truncation (`solver_nedo.py:645-669`).
Keep masked reset and rebind after model changes (`solver_nedo.py:373-414`).

## 1.6 Pseudo code

The loop below shows the relevant phases of the inherited step
(`solvers/vbd/solver_vbd.py:2974-3019, 3036-3048`). Keep Newton's other phases in place.

```text
SolverVBD.step
    initialize bodies, particles and attachments
    run scheduled detection after initialization
    for each iteration
        run scheduled collision detection
        _solve_rigid_body_iteration          # always entered, including cloth alone
        _solve_particle_iteration
        if particle-body attachments exist
            update attachment duals
    if contact forces were requested
        export forces at the final positions
    finalize body and particle state
```

The first hook starts the shared work (`solver_nedo.py:549-611`).
The solver filters inactive and nonfinite rows while staging each result.

```text
_solve_rigid_body_iteration
    if first iteration
        _begin_iterations                   # initialize each active optimizer once
    _propose_updates
    if NeDO integrates bodies
        _apply_rigid_body_update            # apply, truncate if enabled and commit

_propose_updates
    _evaluate_forces                        # one pass at the current positions
    if rigid optimizer is active
        rigid_optimizer.iterate(data, first)
        filter and store the body update
    if particle optimizer is active
        particle_optimizer.iterate(data, first)
        filter and store the particle update
```

The second hook consumes the stored particle update (`solver_nedo.py:645-669`).

```text
_solve_particle_iteration
    if particles are absent
        return
    save the current particle positions
    apply the stored displacement through particle truncation
    particle_optimizer.commit(applied)      # difference from the saved positions
    write the particle positions to state_out
```

Only `_propose_updates` is a new method. The `first` argument is true on the
first round of each step. Each optimizer handles that flag as trained.
Apply updates directly with the existing safety filters and truncation. No line search.

## 1.7 Forks

| Fork | Switch | Options | Ablation entry |
| --- | --- | --- | --- |
| Scope | closed, S18 | Maximal bodies and deformable particles | Rigid chain, cloth and contact |
| Optimizer type | closed, S6 and S7 | Validate the class flag | Direct custom subclass |
| Schedule | closed, S14 and S17 | One proposal and commit per active optimizer per round | Count calls and compare histories |
| Proposal ownership | proposed | One private method called by the first VBD hook | Trace the cloth-only case |

## 1.8 Open questions for the reviewer

1. Should the first VBD hook call the shared proposal method even in particle-only scenes?
   This keeps Newton's loop intact. See the [iteration example](iteration.md).
