# SolverNeDO core design

Review proposal for the [solver design](refactor.md). Source revisions are listed in the [source review](inputs/solver-review.md).

## 2.1 What one iteration does

Rigid coordinates and particle participation are independent. If the scene has active particles,
run their force evaluation, proposal, application and commit on every iteration.
For N iterations, each active optimizer proposes N updates. A reduced line search can evaluate
several trials without adding particle iterations or committing history for a trial.

| Active rigid optimizer | Particle optimizer absent | Particle optimizer active |
| --- | --- | --- |
| None | No learned updates | Particle updates |
| Maximal | Body pose updates | Body pose and particle updates from one force pass |
| Reduced | Generalized acceleration updates | Generalized acceleration and particle updates in each round |

The last cell is a rebuild requirement. The reduced reference rejects particle models
(`solver_nedo_reduced.py:117-120`). Its rigid-only restriction must stay local to the backend.
See the [two-way contact proposal](reduced-particles.md) for this combination.

## 2.2 What the solver shares

`SolverNeDO` owns the physical iterate, force or residual buffers, acceptance and final state.
Each `NeuralDynamicsOptimizer` owns its features, weights, scales and history.
Use one `NeDOStateData` per solver. Keep the existing method signatures (`nedo/optimizer.py:59-104`).

| Call | When | Effect |
| --- | --- | --- |
| `bind(solver)` | After the selected backend is ready | Prepare model-dependent views and caches. |
| `initialize(data)` | Once before the first proposal of a step | Prepare step constants. |
| `iterate(data, clear_history=first)` | Once per active optimizer per iteration | Read the current inputs and propose a change. Apply the checkpoint's first-iteration policy. |
| `commit(applied)` | After the solver determines the actual change | Store the change in the optimizer's trained history units. |
| `reset(world_mask)` | On explicit reset or reduced search rejection | Clear history for the selected worlds. |

The first-iteration flag triggers the trained history policy (`nedo/learned.py:268-274`).
The generalized network keeps its original feature packing, direction head and scale head
(`joint_optimizer.py:150-175, 233-279`). The reduced optimizer performs the scale conversions in
[section 1.5](refactor.md#15-shared-step-data-and-persistent-state).

## 2.3 What each optimizer sees

| Optimizer | Input at iteration k | Proposal and applied update |
| --- | --- | --- |
| Maximal | Force and torque about the center of mass | [B, 6] translation and rotation vector in world coordinates |
| Deformable | Particle force | [P, 3] displacement in world coordinates |
| Reduced | `M a - smooth - constraint` in native DOF order | [W, V] generalized acceleration change |

The position inputs use the negative gradient (`nedo/optimizer.py:36-54`).
The reduced residual uses the positive gradient (`solver_nedo_reduced.py:43-46`).
Keep both conventions. A shared sign conversion would change trained inputs.

## 2.4 One logical loop in SolverNeDO

This proposal shows the execution order. Each active optimizer initializes once.
The particle branch depends only on particle participation. Keep VBD detection and attachment
updates at their original points (`solvers/vbd/solver_vbd.py:2974-3019`).

```
_solve(...):
    if maximal:
        initialize body predictions
    elif reduced:
        initialize qacc from the native warm start
    if particles:
        initialize particle predictions, self-contact and truncation buffers
    for optimizer in active optimizers:
        optimizer.initialize(data)
    if reduced and no particles:
        self._objective()                               # initial rigid-only residual
    for k in range(iterations):
        if reduced and particles:
            predict trial body poses from step-start state and current qacc
        refresh scheduled contacts
        if maximal or particles:
            self._evaluate_forces(...)                  # active position terms, shared contacts once
        if reduced and particles:
            project current body reactions and replace the effective smooth force
            self._objective()                           # same load for residual and search
        if rigid_optimizer is active:
            rigid_update = rigid_optimizer.iterate(data, clear_history=(k == 0))
        if particles:
            displacement = particle_optimizer.iterate(data, clear_history=(k == 0))

        if maximal:
            filter and apply the body update with the original truncation rules
            rigid_optimizer.commit(applied body change)
        elif reduced:
            save qacc before the update
            apply rigid_update directly or search and roll back rejected worlds
            rigid_optimizer.commit(qacc - saved qacc)
            if line_search:
                rigid_optimizer.reset(rejected worlds)
        if particles:
            filter, apply and truncate the staged displacement
            particle_optimizer.commit(applied particle change)
        update enabled attachment constraints
        if reduced:
            self._objective()                           # refresh reactions at the accepted state
```

Position phases follow `solver_nedo.py:549-669`. The reduced steps follow
`solver_nedo_reduced.py:277-289, 303-357`. Preserve the input residual before trial evaluations.
Keep both proposals ahead of either state update. Finalize particles once and integrate reduced
rigid state once after the loop (`solvers/vbd/solver_vbd.py:3036-3048`, `solver_nedo_reduced.py:218-230`).

**Proposed loop ownership.** `SolverNeDO.step` calls `_solve` once. The existing callback is a reference
for numerical order only. Neither `SolverMuJoCo.step` nor `SolverVBD.step` runs inside this schedule.
Call VBD phases explicitly. In reduced mode call MJWarp's forward stages before the loop and its
integrator once afterward. Refresh the accepted `M a` and constraint reactions before integration.
The [migration audit](inputs/reduced-step.md) includes the CPU check and remaining dependencies.

**Where particle forces depend on rigid state.** Inertia, elasticity and self-contact use particle data
(`solver_nedo.py:727-795, 1024-1045`). Attachments and body contacts also read body poses and
can produce reaction forces and torques (`solver_nedo.py:884-910, 931-966, 1010-1023`).
Replace the current assumption that any rigid optimizer owns maximal force buffers.
A reduced iteration changes acceleration. It does not automatically produce an updated contact pose.
The [proposed transfer](reduced-particles.md#33-return-the-reaction-to-generalized-coordinates) projects body wrenches at trial poses once per round.

## 2.5 Checks that distinguish correct schedules

- **Cloth alone.** Run N particle proposals and commits without a rigid optimizer.
- **Maximal body touching cloth.** Verify that both proposals see the same geometry and the shared contact force is evaluated once.
- **Reduced mechanism and independent cloth.** Match two separate reference runs. Force rejection in one rigid world. Check that the particle update still commits once and its history survives.
- **Reduced contact or attachment.** Verify which pose the cloth sees and where the reaction goes. Keep this case open until the interaction rule is selected.
- **Every case.** Compare two iterations of inputs, proposals, realized changes and histories. Check final velocities and ensure each active state is finalized once.

## 2.6 Decision for review

For the proposed [reduced step](inputs/reduced-step.md), should the first implementation reuse Newton's
model conversion and state mapping, or also port them into NeDO? Both options put the loop in NeDO.

**Interaction proposal.** Use the [matched predictor and two-way load](reduced-particles.md).
Refresh each accepted pose before the next contact pass. Keep the load fixed during a reduced search.
Compare with one-way motion as a diagnostic baseline.
