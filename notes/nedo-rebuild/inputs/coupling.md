# Two NeDO instances in Newton 1.8.0

> Archived experiment. Coupling is outside the [current rebuild](../plan.md).

These are CPU observations on the current maximal path at `a0099d8`.
No reduced, GPU or proxy coupling result is claimed.

## Two factories, one class

On two independent boxes, construct one Newton entry per box. Each owns its own body, free joint and shape.
Use `SolverNeDO(view, iterations=2, compile=False)` for the first and five iterations for the second.
Both `SolverCoupled` and `SolverCoupledADMM` constructed distinct solvers with distinct rigid optimizers.
Both completed a 5 ms step. Newton calls the factory separately for each view
(`solvers/coupled/solver_coupled.py:899-917`).

## Replaying one physical step

Use boxes with half extents 0.1 m, centered at (-1, 0, 1) and (1, 0, 1) m.
Use default gravity and zero initial velocities. Call `builder.color()`, finalize on CPU and initialize with `newton.eval_fk`.
Use one substep per entry. Disable cross-entry contacts by leaving the ADMM contact pair list empty.
Run three physical steps of 5 ms, clearing external forces and swapping states after each step.
Compare each run against an independent run with one outer iteration. Keep both local iteration counts fixed.

| ADMM passes | Entry history on retry | Max absolute position difference after steps 1, 2 and 3 [m] | Max absolute difference in rigid last_update after step 3 |
| --- | --- | --- | --- |
| 1 | Reference | 0, 0, 0 | 0 |
| 3 | Current implementation | 0.00003196, 0.00007923, 0.00012458 | 0.323512 |
| 3 | Temporary restore probe | 0, 0, 0 | 0 |

Newton replays public inputs before each ADMM pass (`solvers/coupled/solver_coupled_admm.py:3020-3036, 3842-3857`).
The first box started each pass with identical position, zero velocity and zero external force.
The norm of the incoming optimizer update history was 0, 0.882926 and 1.444839 across the first three passes.
The network defaults to carrying history (`nedo/rigid.py:82`).

The probe used a temporary input notification hook on both instances.
After the VBD hook, save the following buffers on the first positive-dt body pose import.
On a positive-dt restart, copy the saved values back into the original buffers.
Ignore force-only notifications. Let the final pass retain its history.

- `_wp_last_gradient`, `_wp_last_update`, `_wp_older` and `_wp_log_scale` (`nedo/learned.py:243-253`).
- `_rotation` and `_body_adaptive_scale` (`nedo/rigid.py:144-146`, `solver_nedo.py:697-714`).

The probe establishes that restoring these fields together removed the observed difference in this case.
It does not isolate a single field or establish stability when contacts change the applied forces.
The test did not change packaged code or checkpoints.

## Cross-entry contact

Replace the boxes with two spheres of radius 0.1 m centered at x = ±0.099 m, z = 1 m.
Set their body velocities toward each other at 0.5 m/s each. Run one 5 ms step.
Toggle one `SolverCoupledADMM.ContactPair` between entries. Keep the remaining config at its defaults
(`solvers/coupled/solver_coupled_admm.py:583-603, 656-670`).
Relative to disabled contact, the x positions shifted by -0.00006161 m and +0.00006162 m.
This shows a response on both sides. It does not show complete penetration correction.

In a separate stress case, the spheres started at rest at x = ±0.09 m.
Default settings gave no measurable x correction in one step.
With six outer iterations, rho 1000 and Baumgarte 0.5, the spheres crossed in one step.
Several settings changed together. The test does not identify a single cause or a safe parameter range.
