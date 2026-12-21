# Rebuild SolverNeDO for maximal bodies and deformable particles

[Solver design](refactor.md) · [One iteration](iteration.md) · [Review decisions](decisions.md)

Phase one covers rigid bodies alone, particles alone and both in the same scene.
All reduced work belongs to the [future plan](#future-plan). Phase one can ship independently.

## 1. Freeze the numerical reference

Keep [the current solver](https://github.com/AnkaChan/newton-neural/tree/a0099d8d2faeb7fc177c76e8a40367f9f275c210/newton_neural/_src)
runnable in a separate checkout. Record the device, dependencies, precision, seed,
initialization, time step and iteration count with each trace. Establish tolerances
from repeat runs. Use the original weights without retraining or conversion.

| Packaged checkpoint | SHA-256 at `a0099d8` |
| --- | --- |
| `nedo_rigid.pt` | `1fd90fe10844e9aa858500e9fa2243c9273fc727d7dcd8e10f8027f074fad4be` |
| `nedo_deformable.pt` | `996f533c008d34505de1a81e0e2b02581ab55c5fdf078156def78f7103ef2e2d` |

Record a rigid chain, hanging cloth, body-particle contact and an attachment
(`test_nedo.py:873-918, 984-1008, 1417-1440`). Include proposals and applied
changes for two rounds so that an incorrect history appears in the second round.

## 2. Build the new iteration from the optimizer contract

Write the new `SolverNeDO(SolverVBD)` in an isolated implementation branch.
Keep the reference unchanged for comparison. Start with two test optimizers
derived from `NeuralDynamicsOptimizer` that record inputs and return known updates.

- Set up the constructor, VBD registration and default handling.
  Check that custom optimizers work in both roles without extra class attributes.
  Reject an object outside the base class for an active argument (`test_nedo.py:850-851`).
  Check defaults with optional attributes omitted. Load no unused weights.
- Keep `SolverVBD` inheritance. Replace the `super().step` call in `_advance`
  with [NeDO's own schedule](iteration.md#step-order). Remove the two solve hook
  overrides. Keep private Newton imports and version checks in `vbd_access.py`.
  Update the method list for direct calls. Keep the existing attachment penalty
  field (`nedo/vbd_access.py:74-87, 142-143`). Let Newton manage any private
  multiplier storage used by its initialization and reset methods.
- Build the [shared iteration](refactor.md#16-pseudo-code) with one `NeDOStateData`
  per solver. Reuse the force kernels and trained optimizers. Preserve state views,
  sign conventions, normalization, filters and truncation.
- Preserve the [two existing optimizer implementations](force-optimizer.md#21-intent).
  Reuse `LearnedOptimizer` for inference and buffer management. Keep feature
  packing, update decoding and history conversion in the respective subclasses.
- Verify that both proposals finish before any pose or particle write. Count one
  commit per active optimizer per round, including filtered or shortened changes.
  Check zero iterations against the reference without running either optimizer.

## 3. Check a complete step

| Case | What must match the reference |
| --- | --- |
| Step order | Detection before and after prediction when due, per-round detection when due, attachment force and penalty timing, contact export before finalization |
| Rigid chain | Forces, torques, proposed and applied pose changes, transported history |
| Cloth alone | Particle forces, displacements and history in every round, no rigid weights |
| Contact and attachment | Same geometry for both proposals, equal and opposite reactions, correct moments and attachment updates |
| All scenes | Final poses, positions, velocities, requested contact output and collision schedule |
| Two instances | Interleaved steps match standalone replays, including masked reset and model refresh |

Trace zero, one and several rounds. Fail the test if `SolverVBD.step` or either
inherited solve hook runs. Verify one force pass per round even when detection
is skipped. Test both caller-supplied contacts and a solver-owned pipeline.
Check that the two commits see both applied changes and each receives its own
buffer. Compare the [commit timing probe](iteration.md#check-of-commit-timing)
with the rebuilt loop. Check the Newton version error for missing private names
(`test_nedo.py:866-871`).

Run the [attachment comparison](inputs/force-probe.md) with the new force pass.
For scenes with attachments, verify one penalty initialization per step, one
attachment force evaluation per round and zero multiplier update launches.
Compare both finite and infinite stiffness cases with the reference.
Compare gradients, packed features, network directions, scales and histories for
each checkpoint. Run the existing rigid and deformable parity tests, including
rigid frame transport and particle frame equivariance
(`test_nedo.py:453-574, 1599-1625`). Force a truncated update and verify that rigid history stores
the applied direction while particle history stores actual displacement
(`nedo/optimizer_kernels.py:268-292`, `nedo/deformable.py:257-265`).

Compare the first differing intermediate value before comparing trajectories.
Keep existing joint, self-contact and external rigid tests
(`test_nedo.py:1357-1391, 1441-1487`). Do not add a coupling API.

## 4. Review before replacing the reference

Run the CPU suite and compare eager and captured GPU execution after warm-up.
Check allocations during replay, reset behavior, compile time, step time and memory.
Confirm that the checkpoint hashes still match. Document the expected update shape
for each optimizer argument and the particle positions visible during rigid
`commit`. Submit the code separately against `ankac/nedo-solver` after design review.

## Future plan

### Add the generalized reduced optimizer later

Revisit reduced only after the maximal and particle paths pass review.
Use the generalized checkpoint at `480fceb`. Preserve its acceleration objective and
history. The supplied rigid optimizer selects one rigid mode per instance.
Revisit the `formulation` class flag, dual attribute registration, reduced data views
and native options at that stage.

S16 option B keeps model, index, state, control and contact conversion inside NeDO.
Use selected MJWarp functions directly without constructing a `SolverMuJoCo` instance
or replacing its callbacks. See [reduced stepping](inputs/reduced-step.md) and
[the proposed particle reaction](reduced-particles.md). Keep direct updates without line search.

The archived [two-mode API](https://github.com/AnkaChan/newton-neural/blob/4ff97c0527f8f42cdc8daf1578f3be95e37566a9/notes/nedo-rebuild/refactor.md),
[loop](https://github.com/AnkaChan/newton-neural/blob/4ff97c0527f8f42cdc8daf1578f3be95e37566a9/notes/nedo-rebuild/iteration.md)
and [test plan](https://github.com/AnkaChan/newton-neural/blob/4ff97c0527f8f42cdc8daf1578f3be95e37566a9/notes/nedo-rebuild/plan.md)
retain the earlier proposals. S16 B supersedes the earlier conversion options.

### Couple reduced and maximal bodies through a joint

Defer this work until after the current rebuild. A future design must address articulation
partitioning and moving bases before extending the single-mode solver.

Consider a reduced arm connected by a compliant hinge to a maximal body. The arm's forward
kinematics provides one endpoint. The maximal pose provides the other. Evaluate the hinge
once per iteration. The existing joint kernel computes endpoint forces and torques
(`nedo/kernels.py:262-278, 318-324`).

Let `w` be the wrench on the maximal body at the joint. Express both sides at the same
point in the same frame. Let `J_m` and `J_r` map the respective velocities to that point's
linear and angular velocity. Add the following loads to the two equations of motion.

| Side | Load |
| --- | --- |
| Maximal | `J_mᵀ w`, the force and moment about its center of mass |
| Reduced | `−J_rᵀ w`, the generalized reaction on the reduced tree |

If the kernel already returns moments about each body's COM, use those directly with the
corresponding COM Jacobian. The lever arm enters only once. This follows the
[particle reaction projection](reduced-particles.md#33-return-the-reaction-to-generalized-coordinates).

Give each body one pose owner. Exclude the interface hinge from the native reduced tree
and evaluate its drive and limits only once. An ideal hinge also needs a constraint solve
to determine its reaction. A motor torque alone cannot keep the anchors together.
Check a passive hinge with zero motor torque under a transverse load. Measure anchor drift,
verify free rotation about the hinge axis and check equal and opposite reactions at a common point.
