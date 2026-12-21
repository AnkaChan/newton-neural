# Rebuild SolverNeDO around two rigid modes

Start with the [core iteration design](iteration.md), [solver API](refactor.md) and [decision log](decisions.md).
The [earlier per-joint plan](https://github.com/AnkaChan/newton-neural/blob/35b437d/notes/nedo-rebuild/plan.md) is paused.
The milestones below describe future work after review.

## 1. Freeze independent references

Keep the maximal and deformable paths at `a0099d8` and the generalized reduced reference at `480fceb` runnable independently.
Record the actual checkpoint hashes, units, devices, dependencies, precision, seeds, initialization and time step.
Compare each path with its own features, residuals, proposed updates, applied updates, histories and final state.
Use the rigid chain, cloth and contact cases (`test_nedo.py:873-918, 984-1008`) and native coupled trees (`test_nedo_reduced.py:157-184`).
Establish replay tolerances and warm timing on the original configurations. No training or weight conversion.

## 2. Rebuild the iteration logic in SolverNeDO

First reproduce a complete step of each calculation with the shared optimizer calls.
Trace two iterations with a body touching cloth, cloth alone and a reduced batch with a rejected trial.
Compare inputs and histories at each call using the [iteration checks](iteration.md#25-checks-that-distinguish-correct-schedules).
Verify one finalization or integration per step before tuning capture or fused inference.

### Verify two-way reduced and particle updates

Implement the [trial pose and reaction projection proposal](reduced-particles.md) after the independent references agree.
Check the predictor against final integration, then test force signs and virtual work before connecting the optimizers.
Verify one shared contact evaluation per outer iteration, including line search and rollback. Compare one-way and two-way traces.
Test stability with increasing stiffness and decreasing time step. Preserve the checkpoints and report failure cases.

### Move reduced stepping into NeDO

1. Trace the existing callback at entry, first residual, every accepted or rejected update, integration and export.
2. Follow the [reduced step migration](inputs/reduced-step.md). Keep the original checkpoint, constraint rows and integration scheme.
3. Prove the new step runs with the callback, `SolverMuJoCo.step` and MJWarp's native constraint solve disabled. Check exactly one integration.
4. Compare native state, `M a`, constraint forces, accepted costs, histories, observables and final Newton state with the trace.
5. Check native contact conversion, controlled and kinematic bodies, time step changes, masked reset, model refresh and captured replay.

### Integration with Newton

Implement `SolverNeDO(SolverVBD)` under `newton_neural/_src/solvers`. Export it through `newton_neural/nedo.py`.
For optional builder registration, accept the rigid optimizer class and call the matching Newton registration method.
Keep the one-argument VBD default. Defer network construction to the caller or solver setup.
Read and validate the optimizer class attribute `formulation` before binding. Load MuJoCo only for reduced solves.
Retain VBD initialization and preserve phase order under NeDO scheduling. Keep NeDO force and update overrides.
For reduced motion, prepare the native model and data without installing a step callback. Prepare active particle state in either rigid mode.
Preserve reset, model refresh, observables and contact export for the active rigid mode and particles.
Guard inherited methods that read VBD-only state. Share validation and the optimizer lifecycle.
Extend `NeDOStateData` with optional reduced views. Retain the scalar step size and existing body and particle fields.
Keep the existing force and acceleration calculations separate. No common physics interface or factory.
Adapt the generalized joint network to `NeuralDynamicsOptimizer` using its original feature packing, scales and history.
Return a single `Δqacc` tensor from the reduced optimizer. Pass the realized acceleration change to `commit(applied)`.
Keep checkpoint scaling and history normalization inside the optimizer. Keep search and rollback in the solver.
Preserve direct updates, search and inference restrictions of the reduced reference (`solver_nedo_reduced.py:117-142, 303-357`).
Retain maximal rigid and deformable updates from the same force pass (`solver_nedo.py:576-611`).

**Exit when** default and explicit maximal calls agree and the generalized reduced optimizer selects the native acceleration path on its own.
Finalize separate builders for default, explicit maximal and reduced registration. Verify the selected fields
(`vbd.rigid_joint_linear_ke` and `mujoco.condim`) against direct Newton registration.
Also finalize without registration. Compare missing optional fields with native defaults and verify explicit overrides and scene values.
Check that a model with only Newton's default equality attributes still accepts maximal mode. Reject missing required data.
Test an inherited flag and an optimizer whose constructor requires arguments. Registration must never instantiate it.
Reject instances, missing flags and non-rigid classes before modifying the builder.
For each flag, test a custom optimizer that subclasses `NeuralDynamicsOptimizer` directly.
Verify that subclasses inherit the flag. In each argument, test a custom optimizer with no flag.
Require construction to fail before backend allocation or binding for missing, unknown or incompatible flags.
Verify that omitting an optimizer argument still selects the expected default when needed.
Verify that a particle-only scene loads no rigid weights. Reject a particle optimizer in the rigid slot.
Run independent cloth alongside a reduced mechanism and compare both trajectories against their separate references.
Count one particle proposal and commit per iteration even during reduced search and rollback. Test contact and attachment exchange separately.
Verify unused fields are empty and both optimizer calls receive the same instance-local data object.
Test a free joint where position and velocity widths differ. Compare the native position order, residual sign and time step with the reference.
Compare reduced proposals, realized changes, log scales and next-iteration histories against the reference for each supported scale convention.
Test a shortened step, a rounded zero change, an invalid scale and a batch with both accepted and rejected worlds.
Verify that search preserves the original residual for history and resets only rejected worlds.
Compare VBD phase order and contact export against the original maximal and particle solvers.
Construct a reduced solver on a supported uncolored rigid model. Check that it skips VBD rigid initialization and stepping.
Exercise collision schedule queries, reset, model refresh, control, observables and contact export on both paths.
Verify that unsupported VBD-only operations in reduced mode give a clear error.

## 3. Check independent state and history

Create two standalone instances with the same weights and different iteration counts.
Alternate their calls and compare each trajectory with a standalone replay.
Reset selected worlds in only one instance. Verify the untouched histories, scales and native warm starts.
Check that model refresh invalidates the appropriate caches and that saved checkpoints remain unchanged.

**Exit when** interleaved calls reproduce independent runs within each reference tolerance.

## 4. Cut over after review

Check eager and captured execution after warm-up, no host reads or allocations during replay, and stable memory across resets.
Report compile time, step time and inference cost separately for each mode.
Document both standalone modes and their supported scene types. Add a changelog fragment for the public change.
Propose the reviewed implementation against `ankac/nedo-solver` separately. Keep the frozen references available for rollback.
