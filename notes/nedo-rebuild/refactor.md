# SolverNeDO design

- Build one public solver with one rigid coordinate mode per instance.
- Read the [source review](inputs/solver-review.md) and [coupling experiment](inputs/coupling.md).
- References use `newton-neural` at `a0099d8`, reduced files at `480fceb` and Newton 1.8.0 under `newton/_src/`.
- Pseudo code shows the proposed wrapper. The two numerical paths keep their trained objectives.
- Review draft, 2026-12-21. See the [decisions](decisions.md) and [rebuild plan](plan.md). No runtime change.

## 1.1 Intent

Newton constructs a solver for each named entry by calling its factory with a local model view
(`solvers/coupled/solver_coupled.py:484-518, 899-911`).
It validates ownership, then distributes state and manages the substeps of each entry
(`solvers/coupled/solver_coupled.py:620-626, 744-761, 3510-3548`).
The base coupler steps entries independently. An algorithm such as ADMM adds interactions
(`solvers/coupled/solver_coupled.py:465-481`, `solvers/coupled/solver_coupled_admm.py:583-603`).

Choose `"maximal"` or `"reduced"` at construction. Use the same public class in both entries.
Keep the original weights, features, physical residuals and integration rules (Anka, 2026-12-21, chat).
Let the Newton coupler own cross-entry interactions.
Within one instance, bind only the physics and optimizers needed by its view.
Keep independent history for each instance, even when weights match.

## 1.2 Old and new

| | Today (file:line) | New |
| --- | --- | --- |
| Public solver | Maximal inherits VBD (`solver_nedo.py:50`). Reduced wraps MuJoCo (`solver_nedo_reduced.py:74-81, 129-149`). | One `SolverNeDO(SolverBase, CouplingInterface)`. Compose the selected numerical path privately. |
| Maximal | Bodies and particles read the same force pass (`solver_nedo.py:576-611`). | Retain rigid-only, deformable-only and joint rigid-deformable scenes on this path. |
| Reduced | Native acceleration solve on CUDA with complete moving trees (`solver_nedo_reduced.py:117-142`, `reduced.py:264-284`). | Preserve that contract. Use only the generalized reduced network. |
| Optimizers | Two learned subclasses and a reduced container derived from `nn.Module` (`nedo/learned.py:46`, `reduced.py:209-216`). | Every solver-facing optimizer inherits `NeuralDynamicsOptimizer`. Adapt the existing shared network inside the reduced subclass. |
| Coupling | The host requires `CouplingInterface` (`solvers/coupled/solver_coupled.py:382-387`). | Each entry exposes the same hooks and delegates physical queries to its own path. |
| Restart | VBD restores pose history (`solvers/vbd/solver_vbd.py:1682-1710`). NeDO keeps additional history (`nedo/learned.py:226-239`). | Propose saving entry-local history at the physical step boundary and restoring it on retries. |

## 1.3 Argument list

Constructor excerpt. Retain the existing maximal detector, initialization, material and collision options
(`solver_nedo.py:127-159`). The reduced options are proposals.

```
SolverNeDO(
    model: newton.Model,                                    # full model or the entry's ModelView
    *,                                                      # keyword only
    iterations: int = 10,                                   # neural iterations per entry substep
    joint_coordinates_type: str = "maximal",                # one string for the instance (new)
    particle_optimizer: NeuralDynamicsOptimizer | None = None,  # packaged deformable when needed
    rigid_optimizer: NeuralDynamicsOptimizer | None = None,     # packaged maximal when needed
    reduced_optimizer: NeuralDynamicsOptimizer | None = None,   # generalized reduced weights (new)
    precision: Precision | str | None = None,                # native path default
    compile: bool | None = None,                             # native path default
)
```

Resolve the mode before loading weights or importing a numerical backend.
Reject unknown strings, dictionaries and arrays. The earlier per-joint selection is paused.
The default preserves existing calls to `SolverNeDO(model)`.
Map `iterations` to the reduced path's `neural_iterations` (`solver_nedo_reduced.py:104-114`).
Keep `Entry.substeps` and ADMM's outer iteration count on Newton's configuration
(`solvers/coupled/solver_coupled.py:506-518`, `solvers/coupled/solver_coupled_admm.py:654-660`).

Maximal uses the packaged optimizers for active families when omitted (`solver_nedo.py:314-328`).
Propose requiring an explicit generalized reduced optimizer until the release checkpoint is pinned.
Reject an optimizer supplied for the opposite rigid mode. Fail early on an unsupported option.
Retain direct reduced updates by default and the compatible search option (`solver_nedo_reduced.py:109-124, 329-357`).
Keep checkpoints and optimizer state out of the parent Newton model.

## 1.4 Input types

**Coordinate mode** (new). A scene with both modes creates two named Newton entries.

| Member | dtype, shape | Newton counterpart | Meaning |
| --- | --- | --- | --- |
| maximal | str, scalar | Factory argument in `solvers/coupled/solver_coupled.py:487-495` | Position objective for the entry's bodies and particles. |
| reduced | str, scalar | Same factory contract (`solvers/coupled/solver_coupled.py:487-495`) | Native acceleration objective for complete rigid mechanisms. |

Give each entry a unique name. Use global body, joint, particle and shape IDs in the entry.
Validate disjoint ownership within each entity type (`solvers/coupled/solver_coupled.py:744-761`).
Bind the optimizer to the local view. Never index a local history array by an unconverted global ID.
For example, assign a complete robot to `robot` in reduced mode and boxes plus cloth to `objects` in maximal mode.
With ADMM, request a contact pair between those entries. Avoid a second evaluation of that contact inside NeDO.
The current reduced reference rejects particles and assumes matching layouts across worlds
(`solver_nedo_reduced.py:83-86, 119-120`). Check the constructed view before binding.

## 1.5 Data structures on the model

Keep state local to the solver. No new per-joint mode array.
B and P are the local body and particle counts. W counts reduced worlds and V counts native velocity degrees of freedom per world.

**Physical views**

| Attribute | dtype, shape | Meaning |
| --- | --- | --- |
| body_q, body_qd | float32 [B, 7], [B, 6] | Newton poses and center-of-mass twists (`sim/state.py:132-139`). |
| particle_q | float32 [P, 3] | Maximal path particle positions (`nedo/optimizer.py:36-43`). |
| qacc, residual | float32 [W, V] each | Native reduced acceleration and signed acceleration-objective gradient (`solver_nedo_reduced.py:43-46, 159-164`). |

**Proposed private restart storage**

| Attribute | dtype, shape | Meaning |
| --- | --- | --- |
| restarts_enabled | bool, scalar | Set once by Newton before stepping (`solvers/coupled/interface.py:255-266`). |
| history_start | same dtype and shape as each mutable history buffer | Copy gradients, realized updates, older pairs, scale and frame state (`nedo/learned.py:226-239`, `nedo/rigid.py:144-146`). |
| adaptive_start | float32 [B] and [P] when active | Save the adaptive predictor scales for the maximal path (`solver_nedo.py:671-714`). |
| reduced_start | same dtype and shape as each persistent reduced buffer | Include carried history, scale feedback and the native warm start consumed at entry (`embodied.py:106-116, 139-152`, `solver_nedo_reduced.py:277-289`). Audit any further mutable backend state before enabling retries. |

Weights and topology are shared read-only inputs. Save persistent state only when the coupler can retry a step.
A restart replays the entry's entire sequence of substeps. Keep Newton's new force inputs.
A world reset follows the normal masked reset path. A force notification alone cannot replace the saved baseline.
The final replay leaves its history in place for the next physical step.

Delegate gravity and both effective mass queries to the active path.
The reduced adapter must preserve the articulated calculations in `solvers/mujoco/solver_mujoco.py:5499-5587`.
Advertise inertial refresh and full-surface contact support only after checking the actual implementation
(`solvers/coupled/interface.py:283-303`).
ADMM checks the concrete VBD type for certain attachments (`solvers/coupled/solver_coupled_admm.py:2914-2943`).
A wrapper that contains VBD cannot assume it passes that check.

## 1.6 Pseudo code

```
class SolverNeDO(SolverBase, CouplingInterface)

__init__(model, ...):                                            # solver_nedo.py:127
    _validate_mode_and_options(model, joint_coordinates_type)     # one choice for this view
    if joint_coordinates_type == "maximal":
        path = _bind_position_path(model, rigid_optimizer, particle_optimizer)
    else:
        path = _bind_acceleration_path(model, reduced_optimizer)  # generalized network only
    restarts_enabled = False
    for optimizer in path.optimizers:
        optimizer.bind(self)                                     # local state and caches

coupling_notify_iteration_restarts(enabled):                      # solvers/coupled/interface.py:255
    restarts_enabled = enabled
    if enabled:
        _allocate_restart_buffers(path)                          # persistent state only

coupling_notify_input_state_update(state, flags, *, iteration_restart=False, dt=0):  # solvers/coupled/interface.py:240
    if restarts_enabled and dt > 0 and _is_entry_state_import(flags):
        if iteration_restart:
            _restore_entry_history(path)                         # leave new public inputs intact
        else:
            _save_entry_history(path)                            # once before the first local substep
    path.coupling_notify_input_state_update(state, flags, iteration_restart=iteration_restart, dt=dt)

step(state_in, state_out, control, contacts, dt, *, observables=None):  # solver_nedo.py:331
    path.step(state_in, state_out, control, contacts, dt, observables=observables)

reset(state, world_mask=None, flags=None):                        # solver_nedo.py:373
    path.reset_physics(state, world_mask, flags)                  # invalidate selected snapshots
    for optimizer in path.optimizers:
        optimizer.reset(world_mask)
```

Existing names include `step`, `reset` and the optimizer lifecycle
(`solver_nedo.py:331-340, 373-390`, `nedo/optimizer.py:74-104`).
The coupling hook names come from `solvers/coupled/interface.py:240-266`.
The private adapters and snapshot helpers are new. Each path owns exactly one numerical step.
The proposed import check recognizes the initial pose or coordinate distribution for an ADMM pass.
Ignore later force-only and velocity-only updates for snapshot purposes
(`solvers/coupled/solver_coupled_admm.py:3825-3857`).
Verify notification order separately for other couplers.

## 1.7 Forks

| Fork | Switch | Options | Ablation entry |
| --- | --- | --- | --- |
| Solver scope | closed | Anka, 2026-12-21, chat. One mode per instance. Newton couples instances. | Two named entries. |
| Restart history | Design decision | Restore the step-start history on each retry or carry trial history as an extra warm start. | Repeat a no-contact solve with one and three outer iterations. |
| Optimizer argument | API decision | Separate `reduced_optimizer` keyword or share `rigid_optimizer` between both modes. | Constructor compatibility. |
| Initial coupler | Test scope | Validate ADMM first or include proxy coupling in the same milestone. | Contact and restart tests for each supported coupler. |

## 1.8 Open questions for the reviewer

1. Should every retry start with the same NeDO history as the first pass?
2. Should both rigid modes use the existing `rigid_optimizer` keyword?
3. Should ADMM be the first supported Newton coupler?
