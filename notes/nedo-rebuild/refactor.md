# SolverNeDO design

- Build one public solver with one rigid coordinate mode per instance.
- Read the [source review](inputs/solver-review.md).
- References use `newton-neural` at `a0099d8`, reduced files at `480fceb` and Newton 1.8.0 under `newton/_src/`.
- Pseudo code shows the proposed wrapper. The two numerical paths keep their trained objectives.
- Review draft, 2026-12-21. See the [decisions](decisions.md) and [rebuild plan](plan.md). No runtime change.

## 1.1 Intent

The current position path reads one force evaluation for bodies and particles (`solver_nedo.py:576-611`).
The reduced path iterates on generalized acceleration before integrating once (`solver_nedo_reduced.py:218-230, 303-339`).
Both can share an optimizer lifecycle while retaining their numerical rules.

At construction, infer the rigid formulation from `rigid_optimizer` (Anka, 2026-12-21, chat).
The optimizer states which formulation it expects. The solver evaluates the physics and integrates the state.
Keep the original weights, features, physical residuals and integration rules (Anka, 2026-12-21, chat).
Bind only the physics and optimizers needed by the selected mode.
Keep each instance's history independent, even when weights match.

## 1.2 Old and new

| | Today (file:line) | New |
| --- | --- | --- |
| Public solver | Maximal inherits VBD (`solver_nedo.py:50`). Reduced wraps MuJoCo (`solver_nedo_reduced.py:74-81, 129-149`). | One `SolverNeDO(SolverBase)`. Compose the selected numerical path privately. |
| Maximal | Bodies and particles read the same force pass (`solver_nedo.py:576-611`). | Retain rigid-only, deformable-only and joint rigid-deformable scenes on this path. |
| Reduced | Native acceleration solve on CUDA with complete moving trees (`solver_nedo_reduced.py:117-142`, `reduced.py:264-284`). | Preserve that contract. Use only the generalized reduced network. |
| Optimizers | Two learned subclasses and a reduced container derived from `nn.Module` (`nedo/learned.py:46`, `reduced.py:209-216`). | Every solver-facing optimizer inherits `NeuralDynamicsOptimizer`. Adapt the existing shared network inside the reduced subclass. |
| History | The position networks carry gradients and updates (`nedo/learned.py:226-239`). The reduced network keeps history by world and tree (`embodied.py:106-116, 139-152`). | Each optimizer owns its history. Each solver owns its predictor and physical warm start. |

## 1.3 Argument list

Constructor excerpt. Retain the existing maximal detector, initialization, material and collision options
(`solver_nedo.py:127-159`). The reduced options are proposals.

```
SolverNeDO(
    model: newton.Model,                                    # finalized Newton model
    *,                                                      # keyword only
    iterations: int = 10,                                   # neural iterations per step
    particle_optimizer: NeuralDynamicsOptimizer | None = None,  # packaged deformable when needed
    rigid_optimizer: NeuralDynamicsOptimizer | None = None,     # selects formulation, defaults to NeDORigid when needed
    precision: Precision | str | None = None,                # native path default
    compile: bool | None = None,                             # native path default
)
```

Use one rigid optimizer argument. There is no separate mode switch.
Resolve the optimizer before importing the backend or allocating its buffers.
Keep the existing defaults and omit unused families (`solver_nedo.py:286-287, 314-328`).

| Proposed call | Result |
| --- | --- |
| `SolverNeDO(model)` | Use the packaged maximal optimizer for active bodies and the packaged deformable optimizer for particles. |
| `SolverNeDO(model, rigid_optimizer=NeDORigid())` | Use maximal coordinates. |
| `SolverNeDO(model, rigid_optimizer=generalized_reduced)` | Use reduced coordinates with the supplied generalized optimizer and its trained weights. |
| `SolverNeDO(cloth_model, particle_optimizer=cloth)` | Bind the particle optimizer alone for a particle-only scene. |

Map `iterations` to the reduced path's `neural_iterations` (`solver_nedo_reduced.py:104-114`).
Retain direct reduced updates by default and the compatible search option (`solver_nedo_reduced.py:109-124, 329-357`).
Keep checkpoints and optimizer state out of the parent Newton model.

## 1.4 Input types

**Optimizer declaration** (Anka, 2026-12-21, chat). Each optimizer class declares `formulation`.
`SolverNeDO` reads this class attribute and constructs the corresponding physics once at initialization.
Read it before `bind` so backend construction can supply the right state views.
This lets custom optimizers use either convention without a solver-side list of concrete network classes.

| Member | dtype, shape | Reference path | Meaning |
| --- | --- | --- | --- |
| `NeDORigid.formulation` | `Formulation.MAXIMAL`, scalar | `solver_nedo.py:576-611` | Maximal body pose updates. |
| `NeDOReduced.formulation` | `Formulation.REDUCED`, scalar | `solver_nedo_reduced.py:74-86` | Native generalized acceleration updates. |
| `NeDODeformable.formulation` | `Formulation.DEFORMABLE`, scalar | `solver_nedo.py:645-669` | Particle position updates. |

Validate supplied objects against `NeuralDynamicsOptimizer` and their slots.
Reject incompatible declarations and unsupported model combinations before stepping.
For existing custom optimizers that predate this declaration, propose retaining the original slot semantics
(`nedo/optimizer.py:82-93`). An undeclared rigid optimizer then means maximal.
Never silently substitute another formulation for an explicit reduced declaration.

The reduced reference rejects particles and assumes matching layouts across worlds
(`solver_nedo_reduced.py:83-86, 119-120`). Check the model before binding.
Preserve the generalized network's joint masks, scale conventions and pooling
(`joint_optimizer.py:40-61, 150-192, 233-279`).
A per-tree history buffer does not require separate network weights for each mechanism.

## 1.5 Data structures on the model

Keep state local to the solver. No new per-joint mode array.
B and P are the local body and particle counts. W counts reduced worlds and V counts native velocity degrees of freedom per world.

**Physical views**

| Attribute | dtype, shape | Meaning |
| --- | --- | --- |
| body_q, body_qd | float32 [B, 7], [B, 6] | Newton poses and center-of-mass twists (`sim/state.py:132-139`). |
| particle_q | float32 [P, 3] | Maximal path particle positions (`nedo/optimizer.py:36-43`). |
| qacc, residual | float32 [W, V] each | Native reduced acceleration and signed acceleration-objective gradient (`solver_nedo_reduced.py:43-46, 159-164`). |

**Persistent state**

| Attribute | dtype, shape | Meaning |
| --- | --- | --- |
| last_gradient, last_update | float32 [N, D] each | One row per node. D is 6 for rigid bodies and 3 for particles (`nedo/learned.py:223-239`, `nedo/optimizer.py:89-92`). |
| adaptive_scale | float32 [B] or [P] | Separate predictor scales for the active position families (`solver_nedo.py:671-714`). |
| history | float32 [W, V, 3, 2] | Recent reduced gradient and realized direction pairs for the batched reference (`embodied.py:106-116, 139-152`). |

Keep the trained history conventions in the corresponding optimizer.
For rigid bodies, transport vectors to the current frame and record the applied direction
(`nedo/rigid.py:167-174, 212-227`).
For particles, record the applied displacement after truncation (`solver_nedo.py:645-669`).
For reduced coordinates, preserve checkpoint units when recording the realized acceleration change
(`solver_nedo_reduced.py:319-357`).
Keep the physical acceleration warm start separate from the network history
(`solver_nedo_reduced.py:277-289`).

## 1.6 Pseudo code

```
class SolverNeDO(SolverBase)

__init__(model, ...):                                            # solver_nedo.py:127
    _validate_optimizer_slots(rigid_optimizer, particle_optimizer)  # base class and compatible roles
    if solver integrates bodies and rigid_optimizer is None:
        rigid_optimizer = NeDORigid()                            # packaged default
    rigid_kind = _resolve_formulation(rigid_optimizer, rigid slot)   # absent when no rigid solve
    if rigid_kind == Formulation.REDUCED:
        _validate_reduced_model(model, particle_optimizer)       # rigid-only, supported layouts and device
        path = _create_acceleration_path(model)
    else:
        if model has particles and particle_optimizer is None:
            particle_optimizer = NeDODeformable()
        particle_kind = _resolve_formulation(particle_optimizer, particle slot)
        path = _create_position_path(model, rigid_kind, particle_kind)
    path.optimizers = _active_optimizers(model, rigid_optimizer, particle_optimizer)
    for optimizer in path.optimizers:
        optimizer.bind(self)                                     # local state and caches

step(state_in, state_out, control, contacts, dt, *, observables=None):  # solver_nedo.py:331
    path.begin(state_in, state_out, control, contacts, dt)       # predict or initialize native acceleration
    for optimizer in path.optimizers:
        optimizer.initialize(path.data)                         # set up step views
    for k in range(iterations):
        path.evaluate(k)                                        # position forces or native residual
        for optimizer in path.optimizers:
            proposal[optimizer] = optimizer.iterate(path.data, clear_history = (k == 0))
        path.apply(proposal)                                    # filter, truncate or search in native units
        for optimizer in path.optimizers:
            optimizer.commit(path.applied[optimizer])           # record the realized change
        if path uses reduced line search:
            path.reset_rejected_history()                       # clear rejected worlds only
    path.finish(state_out, observables)                          # final state and requested outputs

reset(state, world_mask=None, flags=None):                        # solver_nedo.py:373
    path.reset_physics(state, world_mask, flags)                  # predictor and physical history
    for optimizer in path.optimizers:
        optimizer.reset(world_mask)
```

Existing names include `step`, `reset` and the optimizer lifecycle
(`solver_nedo.py:331-340, 373-390`, `nedo/optimizer.py:74-104`).
The private path helpers are proposed. They express the logical order of operations.
Keep fused evaluation where it produces the same inputs, outputs and history.
The first-iteration flag invokes the checkpoint's history policy (`nedo/learned.py:268-274`).
The position path reads both proposals before applying either.
The acceleration path keeps the native integration and search semantics.

## 1.7 Forks

| Fork | Switch | Options | Ablation entry |
| --- | --- | --- | --- |
| Solver scope | closed | Anka, 2026-12-21, chat. One mode per instance. Defer coupling. | Standalone replays. |
| Optimizer argument | closed | Anka, 2026-12-21, chat. The supplied `rigid_optimizer` determines the formulation. | Constructor compatibility. |
| Formulation selection | closed | Anka, 2026-12-21, chat. Read the optimizer class attribute and construct the physics in the solver. | Substitute a custom subclass. |
| Custom optimizers | Design decision | Allow legacy slot defaults for undeclared optimizers or require an explicit formulation on every custom class. | Existing custom optimizer replay. |

## 1.8 Open questions for the reviewer

1. Should custom optimizers without a formulation declaration keep their original slot behavior?

Closed in review (2026-12-21). Anka chose one rigid optimizer argument with automatic formulation selection.
