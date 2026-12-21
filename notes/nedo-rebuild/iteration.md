# One iteration with maximal bodies and particles

`SolverNeDO._advance` owns the [single loop](refactor.md#16-pseudo-code) and its iteration count.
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
3. Apply the body change first, including optional truncation. Apply the stored
   particle displacement through particle truncation. Keep both realized changes.
4. Commit the body change and then the particle displacement. Copy the particle
   positions to `state_out`. The reference commits the body change earlier,
   before moving particles (`solver_nedo.py:613-669`).
5. The reference calls Newton's attachment multiplier kernel after both writes
   (`solvers/vbd/solver_vbd.py:3004-3020`). [S21](inputs/force-probe.md) proposes
   skipping that kernel. The next force pass still uses both updated positions.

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

## Step order

- Before prediction, resolve contacts, validate observables and check the collision
  schedules. Consume and restore the rigid history flag. A pre-initialization
  detection requests a rigid refresh. Supply default control when needed
  (`solvers/vbd/solver_vbd.py:2937-2960`).
- Initialize bodies, particles and attachments. Use the existing post-initialization
  and per-round detection checks. A force pass is required even when detection is
  skipped (`solvers/vbd/solver_vbd.py:2974-2998`).
- Start each round directly in NeDO. The particle path runs independently of the
  body path. With cloth alone, only the rigid proposal, application and commit drop out.
- After the loop, export requested contact forces before advancing history.
  Finalize bodies before particles, even for cloth alone. The rigid finalizer also
  computes the adaptive particle scale from the step-start velocities
  (`solver_nedo.py:671-715`, `solvers/vbd/solver_vbd.py:3037-3048`).

## Check of commit timing

A CPU probe used the packaged optimizers with the cloth-on-box scene
from `test_nedo.py:971-990`. Both runs used the reference loop for three steps
at 1/300 s with four rounds each. The second run held the applied body update
until just before the particle commit.

All 84 arrays matched exactly. Each round contributed two applied changes and the
gradient and update histories of both optimizers. Each step contributed body poses,
body velocities, particle positions and particle velocities.
This checks only the timing change in that scene. A custom optimizer that reads
live particle positions during rigid `commit` will now see the updated positions.
The packaged rigid optimizer uses the stored rotation and applied change
(`nedo/rigid.py:212-227`).

See the [verification plan](plan.md#3-check-a-complete-step) for the full loop checks.
