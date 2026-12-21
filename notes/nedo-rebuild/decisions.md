# NeDO rebuild review log

## Current scope, 2026-12-21

Anka, chat. “先把maximal加入吧，然后再考虑reduced” sets the phase-one boundary (S18).

- Rebuild one `SolverNeDO` for maximal rigid bodies and deformable particles. Keep the weights and objectives.
- Let `SolverNeDO._advance` run the loop and call VBD methods directly.
- Use one shared iteration count. Run every active optimizer once per round and commit the applied change. No line search.
- Each packaged optimizer implements its own `iterate` and `commit`. Share inference and history management code.
- Use the optimizer arguments to identify their roles. Use VBD registration and defaults in phase one.
- Defer the augmented Lagrangian method (ALM). Use the existing penalty forces.
- Defer reduced stepping, MuJoCo attributes, reduced data fields and all interaction between rigid modes or separate solvers.

## Active review

| ID | Decision | Status |
| --- | --- | --- |
| S18 | Maximal rigid bodies and deformable particles only | agreed |
| S16 | B. Port required conversions into NeDO. Use MJWarp functions without a `SolverMuJoCo` instance. | agreed for later |
| S19 | B. [NeDO owns the loop](refactor.md#16-pseudo-code). Evaluate forces, propose both updates, apply both and commit both. | agreed |
| S20 | A. Omit `formulation` in phase one. Keep the existing base class check. | agreed |
| S21 | [Force assembly](force-optimizer.md#26-pseudo-code). Keep penalty forces and skip the unused attachment multiplier update. | agreed |
| S22 | A. [Keep separate iteration methods](force-optimizer.md#26-pseudo-code). Share inference, buffer management and history helpers. | agreed |

Anka, chat. “A” closes S22. The two packaged optimizers already implement
this split. Keep their checkpoint-specific conversions and independent state.
The rebuild changes how `SolverNeDO` schedules them.

Anka, chat. “目前可以先不考虑ALM” closes S21 for phase one. Keep the existing
attachment law and the step-start penalty calculation. Omit the per-round
multiplier update. See the [CPU comparison](inputs/force-probe.md).

Anka, chat. “B” continues design review with the force pass and optimizer internals.
Implementation remains pending.

Anka, chat. S20 supersedes the flag requirements in S6, S7 and the S12 note for phase one.
Revisit the flag when adding reduced dynamics.

Anka, chat. “B” closes S19. Keep S10 inheritance and replace the first-hook
proposal. NeDO schedules collisions, attachments and finalization. It calls
individual VBD methods and skips the inherited step and both solve hooks.

## Earlier two-mode review

S18 limits the work below to its maximal and particle parts. The [future plan](plan.md#future-plan)
retains the rest. The previous status of each item is recorded here.

| ID | Decision | Status |
| --- | --- | --- |
| S1 | One `SolverNeDO` with a single rigid coordinate mode per instance | agreed |
| S4 | Both rigid modes use `rigid_optimizer`. Remove the separate coordinate selector. | agreed |
| S7 | Read the `formulation` flag on the optimizer class. Custom optimizers can inherit directly from `NeuralDynamicsOptimizer`. | agreed |
| S6 | Require an explicit or inherited `formulation` class attribute. Reject a missing flag at solver construction. | agreed |
| S8 | Reduced `iterate` returns `Δqacc`. The optimizer scales proposals and normalizes the realized change in `commit(applied)`. | agreed |
| S9 | All optimizers use `NeDOStateData`. Add optional reduced fields and leave unused views empty. | agreed |
| S10 | Keep `SolverVBD` inheritance for maximal and deformable stepping. Give reduced mode separate initialization and lifecycle handling. | agreed |
| S11 | Register both VBD and MuJoCo attributes with one builder argument. Select the optimizer at solver construction. | agreed |
| S12 | Allow missing optional attributes and use Newton defaults. Reject missing required data. | agreed |
| S13 | How should callers pass native MuJoCo options to the reduced solve? | deferred |
| S14 | [Core iteration design](iteration.md). Schedule active particles every iteration, regardless of rigid coordinates. | agreed |
| S15 | [Predict body poses and project the opposite contact wrench once per iteration](reduced-particles.md). | proposed |
| S16 | B. Own model and state conversion in NeDO. | agreed for later |
| S17 | Apply each reduced acceleration increment directly. One proposal and one commit per active optimizer per iteration. | agreed |

2026-12-21, Anka, chat. S4 uses the supplied rigid optimizer to select the calculation.
This supersedes the `joint_coordinates_type` keyword and the proposed `reduced_optimizer` argument.

2026-12-21, Anka, chat. “那还是在类里面加一个flag表示formulation吧” revises S7.
The class flag replaces checks against concrete optimizer classes. The spelling of the flag values in the design is a proposal.

2026-12-21, Anka, chat. “A” closes S6. Existing custom optimizers must declare the flag if they do not inherit it.

2026-12-21, Anka, chat. “A” closes S8. Keep the network outputs and weights intact. The solver applies the update and reports the realized change.

2026-12-21, Anka, chat. “ok” is recorded as option A for S9. The reduced field names in the design are proposals.

2026-12-21, Anka, chat. “B” closes S10 and supersedes the earlier D1b proposal. Keep one public solver and reuse the VBD step sequence for position updates.

Anka, chat. “可以” revises S11. One optional call registers both attribute sets. This supersedes passing the optimizer class at registration.

2026-12-21, Anka, chat. “A” closes S12. Registration is optional. The optimizer class still has to declare or inherit its flag.

2026-12-21, Anka, chat. “它不论如何都应该被迭代” closes particle participation. A single physical loop remains a proposal. S10 retains VBD inheritance. Reduced mode still needs particle setup when particles are active.

2026-12-21, Anka, chat. Anka asked to move reduced stepping into NeDO while reusing selected MuJoCo methods.
[The proposal](inputs/reduced-step.md) preserves S10 inheritance and moves phase scheduling into `SolverNeDO`.
The original callback remains a comparison target. Anka selected B before moving reduced to the future plan.

Anka, chat. “我不要线搜索，必须把这部分去掉” settles S17 for the entire rebuild. This supersedes the earlier optional solver behavior.

## Deferred research

Anka, chat. “这一步依然不包含reduced/maximal 耦合” confirms S1.
The [future plan](plan.md#future-plan) keeps the joint force and torque exchange proposal.
Active particles still participate in every iteration with either rigid mode.

Anka suggested “per-iter coupling” as a possible direction. Revisit exchange between individual optimizer iterations in a separate design.
No algorithm, schedule or interface has been selected. Keep the [CPU experiment](inputs/coupling.md) as evidence for that discussion.
The [earlier Newton coupling proposal](https://github.com/AnkaChan/newton-neural/blob/12cb935/notes/nedo-rebuild/refactor.md) and its S2, S3 and S5 questions are paused.

The following log records the [archived per-joint design](https://github.com/AnkaChan/newton-neural/blob/35b437d/notes/nedo-rebuild/refactor.md).
The current scope above supersedes its per-joint decisions.

## Requirements from Anka, chat, 2026-12-21

- R1. “I want you to review the solver design, extract their shared design and put them to a unified framework.”
- R2. “Particularly I want to be able to control whether a joint is solved by maximal or reduced.”
- R3. “Use that review with PR functionality”
- R4. “I want you to create a plan for a from-ground-up rebuild, not just incremental change on existing framework”
- R5. “I want to merge them all into a same solver called SolverNeDO”
- R6. “each optimizer inherits the NeuralDynamicsOptimizer class”
- R7. “I dont want to retrain the network, the current design is proven effective; the wrapper should adapt to the design not the other way around”
- R8. “2, B for now” (joint selection at solver construction).
- R9. “only use the generalized reduced solver trained by NeDO-rigid-reduced. no specialized for now”
- R10. “4, cool” (the division of responsibilities in round 1).

## Earlier review decisions

| ID | Item | Where | Decision |
| --- | --- | --- | --- |
| D1 | One solver named `SolverNeDO` for all three families | Chapter 1.1 | agreed |
| D1a | Every optimizer inherits from `NeuralDynamicsOptimizer` | Chapter 1.2 and 1.3 | agreed |
| D1b | Derive the new solver from `SolverBase` and share the iteration loop | Chapter 1.1 and 1.6 | superseded by S10 |
| D2 | Choose coordinates at solver construction for now | Chapter 1.3 | agreed |
| D2b | Name the constructor argument `joint_coordinates_type` | Chapter 1.3 | agreed |
| D2a | Accept a string, dictionary or array | Chapter 1.3, F1 | agreed |
| D2c | Maximal for an omitted argument and missing dictionary entries | Chapter 1.3, F1a | agreed |
| D2d | Final joint indices and array encoding | Chapter 1.4 | pending |
| D3 | The incoming tree joint determines pose ownership. Outgoing joints may mix modes. Closures supply loads only. | Chapter 1.4 and 1.5 | agreed |
| D4 | Preserve multiple objectives and existing weights without retraining | Chapter 1.2, F2 | agreed |
| D4a | Use only the generalized reduced optimizer for reduced joints | Chapter 1.3 | agreed |
| D4b | Solver owns physics and acceptance. Optimizers own features, inference, history and proposals. | Chapter 1.5 | agreed |
| D5 | Exchange reactions and accept changes across objectives | Chapter 1.6, F4 | pending |
| D5b | NeDO maximal evaluates mixed rigid contacts and the solver projects the reduced force with Jᵀ | Chapter 1.5, F3 | agreed |
| D5a | Maximal parent provides motion and receives the reduced subtree reaction | Chapter 1.5, F5 | agreed |
| D6 | Milestones, verification and cutover | Rebuild plan | pending |

## Decisions taken in review

- 2026-12-21, Anka, chat. R5 closes D1. Maximal rigid, reduced rigid and deformable dynamics share `SolverNeDO`.
- 2026-12-21, Anka, chat. R6 closes D1a. Every optimizer must inherit from `NeuralDynamicsOptimizer`.

- 2026-12-21, Anka, chat, round 1 Q1. D4 replaces the initial common position proposal. See [ADR 0001](../../docs/adr/0001-preserve-nedo-objectives.md).
- 2026-12-21, Anka, chat, round 1 Q2. D2 fixes selection for the solver lifetime. The selector syntax is open.
- 2026-12-21, Anka, chat, round 1 Q3. D4a excludes specialized reduced networks. The number of internal batches is independent of the number of weight sets.
- 2026-12-21, Anka, chat, round 1 Q4. D4b assigns state, detection, residuals, coordinate transforms, acceptance, truncation and integration to the solver. Each optimizer constructs features, runs inference, proposes updates and maintains its history.

- 2026-12-21, Anka, chat, round 2 Q1. D2b records “joint_coordinates_type”.
- 2026-12-21, Anka, chat, round 2 Q1. “A” closes D2a. Support strings, dictionaries and arrays.

- 2026-12-21, Anka, chat, round 2 Q1. “A” closes D2c. Default to maximal.
- 2026-12-21, Anka, chat, round 2 Q2. “2: A” closes D5b for reduced and maximal rigid body pairs.

- 2026-12-21, Anka, chat, round 2 Q3. “A” closes D5a. The [branch examples](inputs/interface.md) explain the extension to several joints on one body. The implementation and validation remain open.

- 2026-12-21, Anka, chat, round 2 Q3 follow-up. “A ok” closes D3. Each dynamic body has one pose update even when its outgoing joints use different modes.

## Archived design interview, round 2

1. Maximal is the default. Indexing and array encoding remain open.
2. NeDO maximal owns mixed rigid contacts. Exclude duplicate native rows.
3. Use the moving maximal parent as a boundary. Check force and moment balance for multiple branches.
4. Decide when to exchange loads. This determines iteration budgets and the acceptance protocol.

The [glossary](../../CONTEXT.md) distinguishes solver, optimizer and objective.
