# Rebuild NeDO from the coordinate map outward

**First review:** [Chapter 1, joint ownership and the shared step](refactor.md#16-pseudo-code).
The [source comparison](inputs/solver-review.md) explains why the reduced optimizer needs a new binding.
Record answers in [decisions.md](decisions.md). These are proposed implementation milestones, subject to design review.

## Target

Build one solver named `SolverNeDO` under `newton_neural/_src` on a clean branch based on `ankac/nedo-solver`.
Keep the existing solvers runnable as independent references. Do not fork either step loop into the replacement.
The first end-to-end demonstration is a driven arm with a reduced shoulder, maximal elbow and reduced wrist touching pinned cloth.
The same model must also run with all three joints maximal, all three reduced, or any of the other six assignments.
A caller changes one constructor argument. No geometry, controls or articulation membership changes.

| Proposed module | Owns | Must stay outside |
| --- | --- | --- |
| `nedo/coordinates.py` | Validated joint choices, packed coordinate ranges and traversal order | Weights and physics |
| `nedo/kinematics.py` | Gather, FK, wrench projection, rotation updates and export | Contact detection |
| `nedo/physics.py` | Inertia, elements, maximal constraints, reduced drives and interaction loads | Network calls |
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

### 2. Establish one coupled residual

For independent state `z`, let `X(z)` give the body poses at their centers of mass.
Use a tangent perturbation `dz`. The FK derivative `J` maps it to world translations and rotation vectors.
At the current iterate, sum inertia, external effects, maximal joint loads, attachments and contact in body space.
Include gravity and external force in the inertial target exactly once.
Compute `load_rigid = Jᵀ wrench + direct_joint_load`. Add drives, limits and actuation on reduced axes only in the direct term.
Compute particle inertia, elasticity, attachments, contact and self-contact in the same scene.
Use the existing force sign for all three views. Apply any sign convention for a trained network in its encoder.
For friction and damping, test virtual work at the frozen iterate without assuming a conservative energy.

**Exit when** a dense CPU Jacobian and the reverse traversal agree on each coordinate.
Check `dot(J dz, wrench) = dot(dz, Jᵀ wrench)` with centered FK differences.
With a hand contact, verify the wrist torque and shifted forearm moment. With a loaded elbow, verify the shoulder reaction.
Count each contact once and compare equal and opposite loads before masking prescribed endpoints.
Double a child's mass and verify the change reaches the movable root. Test that turning a drive off removes only its term.

### 3. Run the new step with deterministic proposals

Implement the chapter's shared loop. Use small known proposals to expose ordering errors before training.
Keep step-start state, accepted state and trial storage separate. Preserve caller contact ownership and the requested collision schedule.
Apply a common fraction to a world's independent motion for coupled truncation.
Check the materialized motion, including swept motion of rotating descendants. Reduce the fraction with a bounded device loop.
If the bound cannot be satisfied, reject the trial. Clear rejected histories and restore any trial contact caches.
Compute exported contact forces at the last accepted geometry.

**Exit when** permuting proposal order leaves the state unchanged.
Check clipped, rejected and non-finite updates, read-only prescribed bodies, pinned particles, two worlds with different assignments and a reset of only one world.
Compare requested and applied changes after quaternion normalization. Verify that no rejected change enters the next iteration.

### 4. Bind and train the three optimizers

Test the common interface with a minimal custom subclass in each optimizer slot.
Reject an unrelated module even if it implements a method named `iterate`.
Reproduce the two position optimizers on their original graphs first.
For a mixed graph, make independent roots the movable body nodes. Map maximal endpoints to their reduced component roots for feature exchange.
Keep same-component constraints in physics even when they add no graph edge. Use the actual endpoint geometry for all loads.
Build joint nodes from the reduced forest and reuse G2's active-axis masks and unit groups (`joint_optimizer.py:155-192`).
Supply the movable base motion as context at a cut. Keep feature graphs separate from the physical interaction list.

Version the objective, sign, units, frames, feature widths, scale groups, history policy and allowed topology in each checkpoint.
Train the reduced head on position residuals and tangent changes. Evaluate mixed root graphs separately and retrain the body head if needed.
Use identical residual and acceptance code for training and deployment.
Mix joint assignments during training and hold out complete mechanisms, contact patterns and time steps.

**Exit when** incompatible weights fail at bind time, homogeneous cases pass their agreed tolerances and held-out mixed scenes improve over the initial predictor.
Compare residual versus iteration and wall time, joint drift, contact penetration, drive error, rejected steps and long-rollout stability.
Report each layout separately. A good all-maximal average cannot mask mixed failures.

### 5. Optimize and cut over

Port the verified traversals to preallocated device buffers. Batch by level and layout where useful.
Check capture and eager parity after warm-up, no host reads or new allocations on replay, and stable memory across resets.
Rebuild the plan and invalidate capture after changes to topology, enabled edges or coordinate selection.
Keep a pure reference path for debugging. Specialize inference only after generic parity.

**Exit when** the full scene matrix, checkpoint migration, CPU reference checks, CUDA capture and before/after timing are reviewed.
Cover the current detector options, external rigid motion, distance constraints, attachments, observables and model refresh
(`test_nedo.py:1357-1459, 1488-1531, 1701-1737`, `solver_nedo.py:1055-1082`).
Publish the API example and compatibility table with a changelog fragment.
Bring the reviewed work back to `ankac/nedo-solver` through a separate PR. Keep the pinned revisions available for rollback.
