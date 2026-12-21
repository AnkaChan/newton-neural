# Rebuild NeDO from the coordinate map outward

> **Paused design.** The current scope selects one rigid mode per SolverNeDO instance and delegates coupling to Newton. See the [decision log](decisions.md). The mixed-joint design below is retained for reference.

**First review:** [Chapter 1, joint ownership and the shared step](refactor.md#16-pseudo-code).
The [source comparison](inputs/solver-review.md) explains why the reduced optimizer needs a new binding.
See [round 1](decisions.md) for the agreed requirements. The integration details below are proposals.
Preserve existing networks, checkpoints and physical objectives. Adapt the wrapper without retraining.

## Target

Build one solver named `SolverNeDO` under `newton_neural/_src` on a clean branch based on `ankac/nedo-solver`.
Keep the existing solvers runnable as independent references. Reuse their numerical routines under one step owner.
The target end-to-end demonstration is a driven arm with a reduced shoulder, maximal elbow and reduced wrist touching pinned cloth.
The same model must also run with all three joints maximal, all three reduced, or any of the other six assignments.
A caller changes one constructor argument. No geometry, controls or articulation membership changes.

| Proposed module | Owns | Must stay outside |
| --- | --- | --- |
| `nedo/coordinates.py` | Validated joint choices, packed coordinate ranges and traversal order | Weights and physics |
| `nedo/kinematics.py` | Gather, FK, wrench projection, rotation updates and export | Contact detection |
| `nedo/physics.py` | Position forces, native acceleration residual and boundary reactions | Network calls |
| `nedo/blocks.py` | Typed views of accepted state, loads, proposals and accepted changes | Integration and time |
| `nedo/optimizers/` | Body, joint and particle encoders, weight checks, scale groups and history | Global state writes |
| `solvers/solver_nedo_unified.py` | Newton entry point, schedule, acceptance, reset and capture | Per-network feature rules |

All three optimizer families must inherit from `NeuralDynamicsOptimizer`.
Keep the implementation private while comparing it with the references.
At cutover, export only one NeDO solver, `SolverNeDO`, from `newton_neural/nedo.py`.
Follow the package layers in `pyproject.toml:181-196`. Pass block views down to the optimizers.
Do not require an optimizer to import its solver or access a private backend context.

## Work in dependency order

### 0. Freeze the reference cases

Save the source revisions from the [review](inputs/solver-review.md), dependency locks, checkpoint hashes, scene builders, seeds, time steps, precision and devices.
Record initial and final states, per-iteration loads, proposed and applied updates, contact wrenches, history and reset masks.
Use the rigid chain, hanging cloth and resting box (`test_nedo.py:873-918`), body-particle contact (`test_nedo.py:984-1008`) and native two-tree reaction (`test_nedo_reduced.py:157-184`).
Measure warm step time and memory separately from compilation and capture.
Repeat runs to establish numerical variation and agree tolerances before comparing implementations.

**Exit when** each trace replays on its source revision. Mark native MJWarp acceleration traces as a separate objective.
Use them to compare physical behavior and inference cost. Do not require equal residuals across objectives.

### 1. Prove coordinate ownership without networks

Implement the plan compiler and a small CPU reference for gather, FK and wrench projection.
Check that omitting the selector matches explicit maximal selection and that sparse overrides preserve maximal on omitted joints.
Use prescribed changes in each independent coordinate. Include off-center masses and rotated joint frames.
Use the same compiled order for the forward and reverse passes.

| Three hinges from world to hand | Independent rigid state | Maximal joint evaluations | Rigid tangent size |
| --- | --- | --- | --- |
| maximal, maximal, maximal | All three body poses | All three | 18 |
| reduced, reduced, reduced | Three angles | None | 3 |
| reduced, maximal, reduced | Shoulder angle, forearm pose, wrist angle | Elbow only | 8 |
| maximal, reduced, maximal | Upper arm pose, elbow angle, hand pose | Shoulder and wrist | 13 |

**Exit when** all eight assignments produce exactly one pose writer per body and one enforcement method per enabled edge.
Test a branched chain, disabled edge, fixed child, ball, free root, prescribed parent and a maximal loop closure.
Reject duplicate parents, an all-reduced cycle, unsupported types and illegal world crossings with joint IDs.
Check that FK followed by export and reimport preserves the independent coordinates and velocities.

### 2. Reproduce the original solves with the frozen networks

Bind the maximal rigid and deformable optimizers to their original position inputs.
Preserve graph construction, masks, frames, signs, normalization, history transport, truncation and reset.
Wrap the generalized reduced network in a `NeuralDynamicsOptimizer` subclass.
Keep the native acceleration objective, warm start, constraint evaluation, integration and checkpoint-specific scale convention.
Use the same parameter set across mechanisms. Store history separately for each world and tree.
Match the shared network's graph, slot order, feedback and pooling (`joint_optimizer.py:150-192, 233-279`).
Use a layout-specific fast path only if it reproduces the generic evaluation on that layout.
Do not add network inputs or select specialized weights for a mechanism.

**Exit when** each original path matches its own trace from step 0 with unchanged checkpoint hashes.
Compare input features, raw outputs, scale, applied update, history and final physical state.
Test custom subclasses in the position slots and reject objects outside the common base.
Verify that a reduced scene with multiple trees uses the same weights and independent histories.

### 3. Prove load exchange across a mixed joint

Test a reduced wrist on a maximal forearm before adding cloth. Then run the [branched interface checks](inputs/interface.md) with both choices for the incoming joint.
Start with a prescribed forearm trajectory, then let its pose respond to the wrist reaction.
The native binding requires complete trees (`reduced.py:264-284`).
Prototype a reduced subtree that sees the moving base through its dynamics without a learned base update.
Compare against an independent constrained dynamics calculation with the same base motion and loads.

For a partitioned mass matrix, the wrist equation includes the product of the joint-to-base mass block and base acceleration.
The reaction at the base includes the corresponding base-to-joint term, the subtree's own inertia and bias, and external loads.
Keep the forearm's own inertia in the maximal calculation only.
A projected external force cannot account for this coupling on its own.

**Exit when** accelerating the forearm with no contact produces the expected wrist motion and reaction.
Verify a static load, offset centers of mass, a driven wrist and a fixed child.
Check virtual work for the external wrench with a finite-difference Jacobian.
Verify that cutting at the elbow removes its native constraint and evaluates its maximal penalty exactly once.
If a boundary fails, identify the wrapper assumption that failed and revise it with the original weights fixed.

### 4. Couple all three families

Start with a reduced hand touching a maximal box. Then add pinned cloth.
Use NeDO maximal for each reduced–maximal rigid contact. Check that the corresponding native row is absent.
Verify equal and opposite contact forces, the moment on the box and the projected hand load Jᵀ f.
Choose a single owner for each remaining contact, attachment and joint row.
Keep step-start state, accepted iterates and scratch previews separate.
Map hand contact loads to generalized forces. Keep the native acceleration residual including inertia and constraints.
Return reactions to the maximal parent through the boundary calculation without adding the hand force twice.

Compare load exchange every iteration with exchange between groups of iterations.
Measure contact penetration, pair forces, net moment, relative joint error, energy drift and elapsed time.
Record the residual for each objective separately. Preserve the reference acceptance and history policy in homogeneous scenes.
For mixed scenes, test an invalid proposal, clipped particle motion and partial resets across two worlds.
Check that a preview never advances the physical state or commits optimizer history.

**Exit when** all eight hinge assignments have one state writer per body and consistent reactions.
Compare with the independent physical reference under the tolerances agreed for each test.
Measure stability over long rollouts. A successful homogeneous replay alone does not establish mixed-scene accuracy.

### 5. Optimize and cut over

Port the verified traversals to preallocated device buffers. Batch by level and layout where useful.
Check capture and eager parity after warm-up, no host reads or new allocations on replay, and stable memory across resets.
Construct a new solver to change the coordinate selection. Rebuild invalidated topology and capture data before reuse.
Keep a pure reference path for debugging. Specialize inference only after generic parity.

**Exit when** the full scene matrix, unchanged checkpoint replay, CPU reference checks, CUDA capture and before/after timing are reviewed.
Cover the current detector options, external rigid motion, distance constraints, attachments, observables and model refresh
(`test_nedo.py:1357-1459, 1488-1531, 1701-1737`, `solver_nedo.py:1055-1082`).
Publish the API example and compatibility table with a changelog fragment.
Bring the reviewed work back to `ankac/nedo-solver` through a separate PR. Keep the pinned revisions available for rollback.
