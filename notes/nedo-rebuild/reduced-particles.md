# Reduced rigid bodies and deformable particles in one NeDO iteration

S15 proposal for [SolverNeDO](iteration.md). This concerns one solver instance.
Keep both checkpoints and their feature formats. Test the changed load distribution before claiming accuracy.

## 3.1 Recommended update

Use a staggered fixed-point iteration. Both optimizers read the same trial geometry.
Refresh the contact load once per outer iteration and hold it fixed during the reduced line search.
A rigid search trial never advances particles. Only the end of the time step advances simulation time.

| Quantity | Lifetime | Owner |
| --- | --- | --- |
| Initial pose and velocity `q0, v0`, particle positions `x0`, time step `h` | Fixed for the step | Solver |
| Native mass matrix, rigid constraint rows and original `qfrc_smooth` | Prepared before iteration | Solver |
| Current acceleration `a_k` and particle positions `x_k` | Accepted iterate | Solver |
| Trial generalized pose, body transforms, COMs and Jacobian data | Scratch, refreshed each iteration | Solver |
| Body reaction force, COM torque and generalized load | Cleared each iteration | Solver |
| Network features, scales and histories | Per optimizer | Optimizer |

## 3.2 Predict the body pose without advancing time

Start the first round with the reduced warm start. For every round, reconstruct the end-of-step pose
from the same step-start state and the current accepted acceleration.

```
a_eff = acceleration used by implicitfast for M times a_k
v_trial = v0 + h * a_eff
q_trial = integrate_position(q0, v_trial, h)
X_trial = forward_kinematics(q_trial)
```

Reproduce the native velocity correction, including free-body handling, in scratch storage
(`mujoco_warp/_src/forward.py:1398-1433`). For a damped slider this is
`a_eff = m * a_k / (m + h * damping)`. Use the joint-specific position update for free,
ball, hinge and slide joints (`mujoco_warp/_src/forward.py:91-151, 155-168`).
Use `kinematics` and `com_pos` on trial data. Convert body order, origins and quaternion layout
for Newton. Preserve prescribed motion for kinematic bodies.

Do not overwrite native step-start kinematics, the mass matrix or rigid constraint rows.
The full advance also changes actuation, history and time (`mujoco_warp/_src/forward.py:398-464`).
Keep that advance outside the loop. Rebuild the trial pose after the final accepted update for
output checks. Compare it with forward kinematics of the final integrated state.

For soft contacts, use `X_trial` and the step-start pose as the two body poses.
Use `x_k` and `x0` for particle positions. The existing friction and damping calculation measures
motion over the physical step (`nedo/kernels.py:688-723`). Refresh the soft contact geometry at
the trial pose. Recheck candidate coverage for fast motion. Keep native rigid contacts separate.

## 3.3 Return the reaction to generalized coordinates

Reuse the NeDO kernels for contact and attachment forces
(`nedo/kernels.py:794-805, 1415-1432`). For a contact force `f` on the cloth,
distribute it to particles with the existing weights. Apply `F = -f` to the body at point `p`.
The kernels already accumulate the world-frame torque `T = (p - COM) × F`.

Project the accumulated body wrenches at the same trial geometry.

```
tau_k = sum over bodies (J_com(q_trial)^T F + J_angular(q_trial)^T T)
```

Equivalently, a single point contact gives `J_point(q_trial)^T F`. Use one representation only.
Map world and body IDs before projection. For welded shapes preserve the moment about the owning COM.
Static or prescribed motion receives no dynamic DOF update. Keep reactions for reporting.

Use `xfrc_accumulate` on trial data with dedicated force and torque inputs and a zeroed result.
It sums the influence on ancestor DOFs without constructing a dense Jacobian
(`mujoco_warp/_src/support.py:275-318`). Keep user-applied forces in the original dynamics input.
For rotating free and ball joints, express the resulting covector in the solver's velocity basis.
Check that the mapping preserves virtual work. This is a frozen external load approximation.
It does not differentiate the full integrator through contact.

## 3.4 Feed the reduced objective exactly once

Use force units. The NeDO kernel already returns forces. No impulse or extra time-step factor is needed.

```
smooth_k = smooth_base + tau_k
r_k(a) = M a - smooth_k - qfrc_constraint(a)
E_k(a) = E_base(a) - dot(a, tau_k)
```

The reduced reference subtracts smooth force in both the gradient and cost
(`solver_nedo_reduced.py:43-70`). Its line search also reads smooth force
(`mujoco_warp/_src/solver.py:1066-1073, 1458-1465`).
Use the same effective load for the current cost, all trial costs, the residual and the search.
Recompute the baseline cost after each load change. Compare costs only within the same frozen load.
Never add the load again as a rigid constraint row or through the external force input.

## 3.5 One round inside the shared loop

```
for k in range(iterations):
    predict body poses from q0, v0, a_k in scratch
    refresh soft contacts at the predicted poses and x_k
    evaluate internal particle forces and shared contact and attachment forces once
    project the opposite body wrenches to tau_k
    set effective smooth force from the saved base and tau_k
    evaluate the reduced residual and baseline cost at a_k
    da = rigid_optimizer.iterate(data, clear_history=(k == 0))
    dx = particle_optimizer.iterate(data, clear_history=(k == 0))
    apply da directly or search with tau_k fixed
    restore a_k in rejected worlds and refresh native reactions and M a
    apply the filtered and truncated particle proposal once
    commit each realized change to its optimizer
    clear only the rejected reduced histories
    update enabled attachment constraints once
```

After the last round, integrate once using the accepted acceleration and refreshed mass product.
Export forces used by the solve separately from any final-geometry diagnostic.
A final contact reevaluation must not inject another force. With a single iteration the load is
based on the warm-start prediction. Finite iterations can leave an interface mismatch.

## 3.6 Alternatives and validation

- **One-way baseline.** Predict the same pose but disable feedback for a diagnostic run. A light mechanism should move differently once feedback is active.
- **Cheaper predictor.** Test `a_eff = a_k` against the matched predictor. Use it only where pose, velocity, contact force and trajectory errors are acceptable.
- **Stiff contact.** If the two-way update oscillates, first test smaller physical substeps. Then compare under-relaxing the shared contact load on both sides, with consistent contact IDs and immediate removal of separated contacts. Measure the effect on the existing checkpoints.

**CPU probes.** Newton 1.8.0, MuJoCo Warp 3.17.0, NeDO maximal reference at `a0099d8`.

1. A 3 kg slider started at rest with damping 100 N·s/m, `h = 0.01 s` and prescribed `a_k = 2 m/s²`.
   The native implicitfast step gave 0.00015 m, matching the corrected prediction. The uncorrected prediction was 0.00020 m.
2. A planar two-hinge arm had link lengths 1 and 0.7 m and trial angles 0.30215 and −0.2012 rad.
   One synthetic tip contact used a 0.02 m particle radius, 0.01 m penetration, 2000 N/m cubic stiffness and zero friction and damping.
   The NeDO kernel returned opposite forces of approximately 10 N. The MJWarp projection gave
   `[-16.798391, -7.000050]` N·m. The largest difference from a centered finite difference of the tip position
   with a 10⁻⁶ rad perturbation was 2.21 × 10⁻⁶ N·m. The simulation clock stayed at zero.

**Before acceptance.** Replay no-contact cases against standalone references. Check free and ball joints,
offset COMs, friction, attachments, multiple worlds, rejection and moving contacts. Measure penetration,
momentum drift in isolated scenes, interface work, residuals and runtime versus iteration count and step size.
The two probes exercise individual operations. They do not establish convergence or validate trained CUDA rollouts.
