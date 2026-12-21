# One iteration with maximal bodies and particles

The [design](refactor.md#16-pseudo-code) uses one loop with a shared iteration count.
For ten iterations in a mixed scene, each optimizer runs ten times.

## Example with a body touching cloth

At the start of round k, the solver has body poses and particle positions.

1. Evaluate forces at these positions. A particle contact contributes a force to the
   particle and the opposite force with its moment to the body
   (`nedo/kernels.py:794-805`). Attachments also act on both sides
   (`nedo/kernels.py:1415-1432`).
2. Ask `NeDORigid` for a translation and rotation. Store the filtered proposal.
   Ask `NeDODeformable` for displacements while both sets of positions are unchanged
   (`solver_nedo.py:576-611`).
3. Apply the body update, including optional truncation. Commit the applied body change.
   Apply the stored particle update through particle truncation. Commit the actual
   displacement (`solver_nedo.py:613-669`).
4. Newton updates attachment duals after both writes. The next force pass sees both
   new positions (`solvers/vbd/solver_vbd.py:2993-3019`).

A particle proposal must never read a body pose from halfway through a round.
The order of writes still matters for truncation. Preserve the reference order.
Scheduled collision detection and optional final force export are separate from the
shared force evaluation (`solvers/vbd/solver_vbd.py:2980-3004, 3036-3048`).

## Calls per iteration

| Scene | Shared force passes | Rigid proposals and commits | Particle proposals and commits |
| --- | --- | --- | --- |
| Rigid chain | 1 | 1 each | 0 |
| Cloth alone | 1 | 0 | 1 each |
| Body and cloth | 1 | 1 each | 1 each |

Call `initialize(data)` once per active optimizer before the first proposal of a step.
Pass `clear_history=True` only on the first round. Keep the network's own history
policy (`nedo/optimizer.py:59-104`, `nedo/learned.py:268-274`).
A zero or truncated update still counts as a commit.

## Why the first hook also runs for cloth

Newton calls `_solve_rigid_body_iteration` before `_solve_particle_iteration` on
every round, even in a scene with no bodies (`solvers/vbd/solver_vbd.py:2993-3004`).
Call the proposed `_propose_updates` unconditionally in the first hook.
Only the application of the body update depends on rigid motion.
The second hook consumes the stored particle update once.

See the [verification plan](plan.md#3-check-a-complete-step) for the trace that tests this order.
