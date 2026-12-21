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
The solver controls the iteration loop, computes forces, applies changes and reports what moved.
Each optimizer knows how to use that information with its own network.
See [ADR 0001](../../docs/adr/0001-preserve-nedo-objectives.md).

## 1.2 Old and new

The reference already exports both optimizers and one solver (`newton_neural/nedo.py:4-24`).
Use it as a numerical reference for a fresh implementation of the iteration.

| Component | Today | Rebuild |
| --- | --- | --- |
| Step | `_advance` calls the inherited step (`solver_nedo.py:357-371`). | Let `SolverNeDO._advance` run the loop and call the existing phase methods directly. |
| Proposals | The rigid hook evaluates forces and calls both optimizers (`solver_nedo.py:568-611`). | Call `_evaluate_forces` and `_propose_updates` directly in every round, including cloth alone. |
| Application | Two hooks update poses and particles in order (`solver_nedo.py:613-669`). | Apply both staged updates in reference order, then commit both applied changes. |
| Custom optimizers | Binding checks the base class (`solver_nedo.py:314-328`). | Keep the base class check. The constructor argument determines the role. |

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
The constructor argument tells the solver which update to expect. Existing custom
optimizers need no new class attribute. The packaged optimizers keep their own
[`iterate` and `commit` methods](force-optimizer.md#21-intent).

| Argument | Packaged optimizer | Output in world coordinates |
| --- | --- | --- |
| `rigid_optimizer` | `NeDORigid` | [B, 6] center of mass translation (m) and rotation vector (rad) |
| `particle_optimizer` | `NeDODeformable` | [P, 3] displacement (m) |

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

Keep `SolverNeDO(SolverVBD)` and the public `step` entry through `_work.run`
(`solver_nedo.py:331-371`). Replace the call to `super().step` with the loop below.
NeDO calls the relevant Newton methods directly. Neither VBD solve hook runs.

```text
SolverNeDO._advance
    resolve contacts, validate observables and apply module options
    consume the rigid history flag and resolve collision schedules
    validate truncation schedules and run pre-initialization detection
    resolve control and initialize bodies, particles and attachments
    run scheduled post-initialization detection
    for each iteration
        run scheduled rigid and particle self-contact detection
        if first iteration
            _begin_iterations                 # initialize each active optimizer once
        _evaluate_forces                      # one pass for both sides
        _propose_updates(first)               # no position writes
        _apply_updates                        # body first, then particles
        _commit_updates                       # actual changes after truncation
    if contact forces were requested
        _export_contact_forces                # final positions, before finalization
    _snapshot_rigid_contact_history
    _finalize_rigid_bodies                    # also updates particle predictor scales
    _finalize_particles
```

Preserve Newton's setup, detection and output order
(`solvers/vbd/solver_vbd.py:2937-2960, 2974-2998, 3037-3048`).
Initialize attachment penalties once per step. Recompute attachment forces
each round using the [existing penalty law](inputs/force-probe.md#source-check).
Use NeDO's existing initialization and finalization overrides
(`solver_nedo.py:440-548, 671-715`). Keep the current rejection of tendons
(`solver_nedo.py:181-184`). See the [phase details](iteration.md#step-order).

The three proposed private methods separate the work in `solver_nedo.py:568-669`.
Use the round index for `first`. Preserve the existing filtering and truncation rules.

```text
_propose_updates(first)
    if rigid optimizer is active
        rigid_optimizer.iterate(data, first)
        filter and store the body update
    if particle optimizer is active
        particle_optimizer.iterate(data, first)
        filter and store the particle update

_apply_updates
    if rigid optimizer is active
        apply the body update and retain the change after optional truncation
    if particle optimizer is active
        apply the particle update through truncation and retain the displacement

_commit_updates
    if rigid optimizer is active
        rigid_optimizer.commit(applied_body)
    if particle optimizer is active
        particle_optimizer.commit(applied_particle)
```

Keep the applied changes in separate solver buffers until both commits finish.
Copy the resulting particle positions to `state_out` after the particle commit.
With zero rounds, skip optimizer initialization and all three methods.
Run the normal step setup and finalization. No line search.

## 1.7 Forks

| Fork | Switch | Options | Ablation entry |
| --- | --- | --- | --- |
| Scope | closed, S18 | Maximal bodies and deformable particles | Rigid chain, cloth and contact |
| Optimizer role | closed, S20 | Use the constructor argument | Direct custom subclass in each role |
| Schedule | closed, S14 and S17 | One proposal and commit per active optimizer per round | Count calls and compare histories |
| Loop ownership | closed, S19 B | NeDO schedules the phases and reuses VBD methods | Trace mixed and cloth-only scenes |

## 1.8 Open questions for the reviewer

The [design decisions](decisions.md#active-review) are recorded. The [implementation plan](plan.md) is ready for final review.
