# NeDO rebuild review log

## Current scope, 2026-12-21

Anka paused the mixed-joint design in chat. “目前NeDO就支持binary 选择maximal/reduced，他们的耦合就用newton的官方coupled solver吧”

- Keep one public `SolverNeDO`. Choose `joint_coordinates_type="maximal"` (default) or `"reduced"` once per solver instance.
- Preserve the existing objectives, checkpoints, generalized reduced optimizer and `NeuralDynamicsOptimizer` interface.
- Delegate coupling between instances to Newton's experimental coupled-solver framework (`solvers/coupled/__init__.py:9-21`).
  The base class steps entries independently and reconciles state (`solvers/coupled/solver_coupled.py:465-481`).
  Two maximal entries ran with different settings on CPU. Reduced coupling remains unverified. See the [experiment](inputs/coupling.md).
- Pause per-joint maps and arrays, mixed trees, custom reaction transfer and the internal exchange schedule. No new implementation work in this round.

## Active review

| ID | Decision | Status |
| --- | --- | --- |
| S1 | One `SolverNeDO`, two string modes, Newton owns coupling | agreed |
| S2 | Implement `SolverBase` and `CouplingInterface` on the public class | agreed in chat, 2026-12-21 |
| S3 | Restore NeDO history from the physical step start on each coupled retry | proposed |
| S4 | Separate reduced optimizer keyword or reuse `rigid_optimizer` | pending |
| S5 | Validate ADMM first, assess proxy support separately | proposed |

Review [section 1.6](refactor.md#16-pseudo-code) for restart handling.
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
| D1b | Derive the new solver from `SolverBase` and share the iteration loop | Chapter 1.1 and 1.6 | pending |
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
