# Rebuild SolverNeDO around two rigid modes

Start with the [solver design](refactor.md) and [decision log](decisions.md).
The [earlier per-joint plan](https://github.com/AnkaChan/newton-neural/blob/35b437d/notes/nedo-rebuild/plan.md) is paused.
The milestones below describe future work after review.

## 1. Freeze independent references

Keep the maximal and deformable paths at `a0099d8` and the generalized reduced reference at `480fceb` runnable independently.
Record the actual checkpoint hashes, units, devices, dependencies, precision, seeds, initialization and time step.
Compare each path with its own features, residuals, proposed updates, applied updates, histories and final state.
Use the rigid chain, cloth and contact cases (`test_nedo.py:873-918, 984-1008`) and native coupled trees (`test_nedo_reduced.py:157-184`).
Establish replay tolerances and warm timing on the original configurations. No training or weight conversion.

## 2. Build the public entry point and the two private paths

Implement one class under `newton_neural/_src/solvers`. Export it through `newton_neural/nedo.py`.
Select the numerical path at construction. Keep backend imports lazy.
Share validation, optimizer lifecycle, state notifications, reset and the coupling contract.
Keep position residual evaluation and native acceleration evaluation in separate private modules.
Adapt the generalized joint network to `NeuralDynamicsOptimizer` using its original feature packing, scales and history.
Preserve direct updates, search and inference restrictions of the reduced reference (`solver_nedo_reduced.py:117-142, 303-357`).
Retain maximal rigid and deformable updates from the same force pass (`solver_nedo.py:576-611`).

**Exit when** default and explicit maximal calls agree, both paths reproduce their own traces, and incompatible mode choices produce clear errors.
Check the constructor, masks, reset, model refresh, control, observables and contact export for each path.

## 3. Implement Newton entry semantics

Construct two named entries with different iteration counts and independent optimizer histories.
Register disjoint bodies, joints, particles and shapes. Preserve native tree boundaries and matching reduced layouts across worlds.
Delegate mass, gravity, input notifications and capability queries to the selected backend.
Check model invalidation and reset masks against local view indices.
Test one and multiple entry substeps independently of the ADMM pass count.

**Exit when** the [no-contact replay](inputs/coupling.md) is invariant to outer iterations under the proposed history policy.
Compare positions, rotations, velocities, optimizer history, predictor scales and native warm starts.
Repeat with a nonempty carry history, a masked reset and a force-only notification.
Ensure a retry preserves the new coupling forces. Measure snapshot memory and replay time.

## 4. Validate cross-entry physics

Start with ADMM as a candidate. Use Newton's own interaction configuration.
Reproduce the two-sphere contact probe. Add a complete reduced mechanism contacting a maximal box.
Run the same mechanism against particles in a separate maximal entry. Check gravity, effective mass and force direction.
Measure penetration, impulse, energy change, long-rollout drift and sensitivity to time step and ADMM settings.
Keep the failing sphere case as a regression input. Establish a tested range before recommending parameters.
Check hard and same-entry attachments explicitly against the host type checks
(`solvers/coupled/solver_coupled_admm.py:2914-2943`).
Track proxy support separately until its own rewind and force-harvest hooks are verified.

**Exit when** the requested modes pass on supported devices and the compatibility matrix identifies unsupported combinations.
Do not infer reduced compatibility from two successful maximal entries.

## 5. Cut over after review

Check eager and captured execution after warm-up, no host reads or allocations during replay, and stable memory across resets.
Report compile time separately from step time, ADMM overhead and per-entry inference cost.
Document both standalone modes and the Newton coupling example. Add a changelog fragment for the public change.
Propose the reviewed implementation against `ankac/nedo-solver` separately. Keep the frozen references available for rollback.
