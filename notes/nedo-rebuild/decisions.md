# NeDO rebuild review log

## Requirements from Anka, chat, 2026-12-21

- R1. “I want you to review the solver design, extract their shared design and put them to a unified framework.”
- R2. “Particularly I want to be able to control whether a joint is solved by maximal or reduced.”
- R3. “Use that review with PR functionality”
- R4. “I want you to create a plan for a from-ground-up rebuild, not just incremental change on existing framework”
- R5. “I want to merge them all into a same solver called SolverNeDO”
- R6. “each optimizer inherits the NeuralDynamicsOptimizer class”

## Review decisions

| ID | Item | Where | Decision |
| --- | --- | --- | --- |
| D1 | One solver named `SolverNeDO` for all three families | Chapter 1.1 | agreed |
| D1a | Every optimizer inherits from `NeuralDynamicsOptimizer` | Chapter 1.2 and 1.3 | agreed |
| D1b | Derive the new solver from `SolverBase` and share the iteration loop | Chapter 1.1 and 1.6 | pending |
| D2 | Constructor selection by finalized joint ID, maximal default | Chapter 1.3, F1 | pending |
| D3 | Reduced forest, movable roots and maximal closures | Chapter 1.4 and 1.5 | pending |
| D4 | Position residual and new reduced training contract | Chapter 1.2, F2 and plan step 4 | pending |
| D5 | Accept or reject by world, commit realized changes | Chapter 1.6, F3 | pending |
| D6 | Milestones, verification and cutover | Rebuild plan | pending |

## Decisions taken in review

- 2026-12-21, Anka, chat. R5 closes D1. Maximal rigid, reduced rigid and deformable dynamics share `SolverNeDO`.
- 2026-12-21, Anka, chat. R6 closes D1a. Every optimizer must inherit from `NeuralDynamicsOptimizer`.

## Design interview

The [glossary](../../CONTEXT.md) distinguishes the solver from an optimizer.
Resolve these independent questions first. The indented decisions depend on the answer above them.

1. Which physics must the rebuilt solver preserve? In particular, must existing reduced checkpoints reproduce the native acceleration solve?
   - Decide the common objective, the units and sign of optimizer inputs, and which weights require training.
2. When can a joint change its coordinate choice?
   - Decide how to specify the choice, when to rebuild the graph and how to transfer state and history.
3. How many optimizer instances can own the same kind of coordinate in one scene?
   - Decide how to assign optimizers, share weights and isolate histories.
4. Which parts of the iteration belong to the solver and which belong to the optimizer?
   - Decide the common method signatures, state views, acceptance rules and reset behavior.
