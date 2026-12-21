# SolverNeDO design decisions

## Active review

| Decision | Design rule | Reason |
| --- | --- | --- |
| Scope | Solve maximal rigid bodies and deformable particles in one solver. | A scene can have bodies, particles or both. |
| Public API | Use the Newton 1.8.0 `SolverBase.step` contract and `SolverVBD` names and defaults for shared arguments. | A scene can specify its iteration count and joint parameters through `model.vbd`. |
| Step | `SolverNeDO.step()` owns the loop and calls individual Newton VBD methods. | One iteration count governs all active optimizers. |
| Forces | Evaluate both sides of each interaction at the same configuration. | The forces and moments describe one contact or attachment. |
| Constraints | Use penalty forces. Compute a hard attachment's penalty once per step. | Each round needs only the current geometry, step-start data and penalty parameters. |
| Application | Stage both proposals, apply the body and particle changes, then commit both. | Each optimizer records what the solver applied after filtering and truncation. |
| Roles | Select optimizers through `rigid_optimizer` and `particle_optimizer`. | The argument determines the expected update shape. |
| Networks | Each optimizer implements its own `iterate` and `commit`. Share inference and history utilities. | The [trained representations](../../docs/adr/0001-preserve-nedo-objectives.md) use different frames and units. |

Review the [solver](refactor.md), [optimizer calculations](force-optimizer.md) and
[implementation plan](plan.md). The [glossary](../../CONTEXT.md) defines the terms.
