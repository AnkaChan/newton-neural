# One contact pass per NeDO iteration

Deferred S15 proposal for the [future reduced solver](plan.md#future-plan). Both optimizers read the same geometry.
Each computes one update and commits its realized change. Advance time once after the loop.

## 3.1 Predict the rigid pose

From the step-start state and current acceleration, predict the end pose in scratch buffers.
Use the same velocity correction and joint integration as the final implicitfast step
(`mujoco_warp/_src/forward.py:91-168, 1398-1433`). Run forward kinematics on the predicted joint positions.
Keep the original pose for friction and damping (`nedo/kernels.py:688-723`).

## 3.2 Evaluate contact once

Use the existing force kernels (`nedo/kernels.py:794-805, 1415-1432`).
The cloth receives force `f`. The body receives `-f` and torque `(p - COM) × (-f)`.
Both optimizers see these loads before either moves.

## 3.3 Return the reaction to generalized coordinates

Use `xfrc_accumulate` at the predicted pose to project the body forces and COM torques
(`mujoco_warp/_src/support.py:275-318`). For a point force this gives `tau = J_pointᵀ (-f)`.
Clear the projection buffer each round. Preserve the original smooth force and include the new load once
in the reduced residual (`solver_nedo_reduced.py:43-46`).

```
for k in range(iterations):
    predict body poses from q0, v0 and qacc
    compute particle forces and shared contacts once
    tau = project this round's body reactions
    refresh native reactions and M qacc
    data.residual = M qacc - smooth_base - constraint - tau
    da = rigid_optimizer.iterate(data, clear_history=(k == 0))
    dx = particle_optimizer.iterate(data, clear_history=(k == 0))
    copy qacc into preallocated before buffer
    qacc += da
    rigid_optimizer.commit(qacc - before)
    apply the particle displacement with existing filtering and truncation
    particle_optimizer.commit(applied displacement)
```

Refresh the mass product and native constraint forces before the final integration.
With no particle load, this reduces to the original direct acceleration update.
With stiff contact, measure penetration and oscillation across time steps and iteration counts.

## 3.4 Validation

**CPU probes.** Newton 1.8.0, MuJoCo Warp 3.17.0, NeDO maximal reference at `a0099d8`.

1. A 3 kg slider started at rest with damping 100 N·s/m, `h = 0.01 s` and prescribed `a_k = 2 m/s²`.
   The native implicitfast step gave 0.00015 m, matching the corrected prediction. The uncorrected prediction was 0.00020 m.
2. A planar two-hinge arm had link lengths 1 and 0.7 m and predicted angles 0.30215 and −0.2012 rad.
   One synthetic tip contact used a 0.02 m particle radius, 0.01 m penetration, 2000 N/m cubic stiffness and zero friction and damping.
   The NeDO kernel returned opposite forces of approximately 10 N. The MJWarp projection gave
   `[-16.798391, -7.000050]` N·m. The largest difference from a centered finite difference of the tip position
   with a 10⁻⁶ rad perturbation was 2.21 × 10⁻⁶ N·m. The simulation clock stayed at zero.

**Before acceptance.** Replay no-contact cases against standalone references. Check free and ball joints,
offset COMs, friction, attachments, multiple worlds and moving contacts. Measure penetration,
momentum drift in isolated scenes, interface work, residuals and runtime versus iteration count and step size.
The two probes exercise individual operations. They do not establish convergence or validate trained CUDA rollouts.
