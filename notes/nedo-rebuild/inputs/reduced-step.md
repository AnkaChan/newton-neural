# Move reduced stepping into SolverNeDO

Design proposal for Newton 1.8.0 and MuJoCo Warp 3.17.0. See the [core loop](../iteration.md).

## Control flow

Today the reduced solver replaces a private method on a Newton solver instance.
Newton calls it between importing the state and exporting the result
(`solver_nedo_reduced.py:145-149, 209-230`, `solvers/mujoco/solver_mujoco.py:5157-5177`).
The reduced solver already runs the neural iterations itself. The replacement controls where they run.

Let `SolverNeDO.step` own the complete time step. Call the [shared loop](../refactor.md#16-pseudo-code)
directly. Keep MJWarp model and data arrays available only where the reduced calculation needs them.
The optimizer reads `NeDOStateData` and returns a change in acceleration. It never advances time.

| Phase | NeDO responsibility | Existing code to reuse |
| --- | --- | --- |
| Setup | Validate supported layouts, create native arrays and bind optimizers. | Newton conversion and native index maps (`solvers/mujoco/solver_mujoco.py:4908-4922, 9255, 9673`). |
| Input | Validate contacts and observables. Preserve the device and stream, control mapping, state refresh cadence, kinematic references, time step and overflow clearing. | Newton's GPU input sequence (`solvers/mujoco/solver_mujoco.py:5119-5120, 5157-5173`). |
| Dynamics | Call position, velocity, actuation and acceleration stages in order. Preserve factorization flags. | MJWarp exports (`mujoco_warp/__init__.py:44-49`) and the reduced reference (`solver_nedo_reduced.py:218-223`). |
| Iterations | Warm start, evaluate the trained residual, propose, search or apply, roll back and commit. Run each active particle update once per round. | NeDO objective and update order (`solver_nedo_reduced.py:232-289, 303-357`). |
| Integration | Refresh accepted reactions and mass product. Run optional post-constraint inverse dynamics and exactly one implicit integration. | `solver_nedo_reduced.py:227-230`, `mujoco_warp/__init__.py:49, 91`. |
| Output | Write Newton rigid state, requested body and contact outputs, overflow and step count. Preserve particle writes. | Newton export sequence (`solvers/mujoco/solver_mujoco.py:5175-5209`). |

Avoid full MJWarp `forward`, `step` and `step2`. They can run the native constraint solver and replace the learned acceleration
(`mujoco_warp/_src/forward.py:2232-2255, 2270-2283, 2306-2320`).
Keep the existing supported settings, including implicitfast integration and pyramidal friction
(`solver_nedo_reduced.py:117-144`).

## Remaining dependencies

**Recommended first port.** Reuse Newton's model construction and conversion routines. It is acceptable for
this version to retain a `SolverMuJoCo` instance for that work. Never call its step or replace its methods.
Concentrate calls to private conversion routines at initialization, input and output. Preserve reset, model
refresh and native contact mapping. This trades the callback for dependencies on those routines.
Keep version-specific calls out of the optimizer.

**Larger port.** Remove the Newton solver instance too. Extract only the required model conversion,
index maps, control, contact and state conversions. Test free-joint order, frame conventions, limits,
actuators and world offsets against Newton before dropping the shared conversion code.

Both versions still depend on MJWarp for the trained mechanics. The reference uses internal constraint
workspace initialization, row refresh and optional line search
(`solver_nedo_reduced.py:165-174, 232-242, 291-301`). Pin these calls to the tested version.
Do not replace the reduced objective with a VBD penalty or run a second rigid solve.

## CPU check of the integration boundary

On MuJoCo Warp 3.17.0, use one 3 kg slider initially at rest with zero gravity and a 0.01 s time step.
Disable the native constraint solve by making its entry point raise on invocation. Call the four forward
stages directly. Set acceleration to 2 m/s² and call `implicit` once per independent trial.

| Input to the integrator | Velocity after step | Position after step | Time |
| --- | --- | --- | --- |
| Leave `d.efc.Ma` at zero | 0 m/s | 0 m | 0.01 s |
| Refresh it with `mul_m(m, d, d.efc.Ma, d.qacc)` | 0.02 m/s | 0.0002 m | 0.01 s |

The tested implicitfast branch consumes `d.efc.Ma` (`mujoco_warp/_src/forward.py:1408-1433`).
In the actual solve retain the full constraint refresh after acceptance or rollback.
The slider check covers stage ordering and integration only. CUDA, trained inference, constraints,
Newton state conversion and rigid-particle interaction still need separate replay tests.
