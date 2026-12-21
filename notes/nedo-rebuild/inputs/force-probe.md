# Do NeDO attachments use the VBD multiplier?

The [force design](../force-optimizer.md) omits VBD's per-round attachment multiplier update in phase one.
Keep the attachment force and the step-start penalty calculation.

## Source check

Newton 1.8.0 prepares the attachment penalty `rho` and retains the multiplier
`lambda` at step start (`solvers/vbd/solver_vbd.py:2732-2769`).
It computes `rho` from the material, time step, effective masses and stiffness
independently of the retained multiplier
(`solvers/vbd/particle_vbd_kernels.py:2004-2016, 2053-2066`).
Its per-round dual update only writes `lambda`
(`solvers/vbd/rigid_vbd_kernels.py:1767-1784`).

NeDO passes `rho` to its attachment force kernel (`solver_nedo.py:884-910`).
For a finite stiffness the kernel uses the specified spring and damping.
For an infinite stiffness it substitutes `rho` and sets damping to zero.
Neither path reads `lambda` (`nedo/kernels.py:1379-1432`).

## CPU comparison at a0099d8

Use the attachment test layout (`test_nedo.py:1417-1440`) with a dynamic box
centered at height 1 m and a local attachment point at height −0.2 m.
Use the same box shape, cloth and particle mass. Start the particle at 0.79 m,
one centimeter below the anchor. Use damping 0.2 and run separate cases with
stiffness 50 N/m and infinite stiffness.

Run three steps of 1/240 s with four iterations each using the packaged
optimizers and no contact array. Repeat each case with only the launch of
`update_duals_particle_body_attachments` suppressed. Verify 12 skipped launches.
Both runs use the original solver. Read the feature width, history length and
scale count from each loaded network.

| Packaged model | Features per node | History length | Scales per group |
| --- | --- | --- | --- |
| `NeDORigid` | 42 | 3 | 2 |
| `NeDODeformable` | 22 | 3 | 1 |

For each case, compare 36 arrays from the force passes and 36 from step ends.
Each round supplies body forces, torques and particle forces. Each step supplies
four state arrays and each optimizer's features, last gradient, last update and log scale.

| Stiffness | Finite arrays with exact equality | Final private multiplier |
| --- | --- | --- |
| 50 N/m | 72 of 72 | Nonzero in the reference, zero when skipped |
| Infinite | 72 of 72 | Nonzero in the reference, zero when skipped |

This checks two CPU cases. A custom optimizer that inspects Newton's private
multiplier would observe a change. The probe does not test GPU performance,
remove the inherited buffer or change how attachments transfer forces.
