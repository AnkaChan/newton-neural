# SolverNeDO core design

Review proposal for the [solver design](refactor.md). Source revisions are listed in the [source review](inputs/solver-review.md).

## 2.1 What one iteration does

Rigid coordinates and particle participation are independent. If the scene has active particles,
run their force evaluation, proposal, application and commit on every iteration.
For N iterations, each active optimizer proposes and commits exactly N updates. Apply the full reduced increment once.

| Active rigid optimizer | Particle optimizer absent | Particle optimizer active |
| --- | --- | --- |
| None | No learned updates | Particle updates |
| Maximal | Body pose updates | Body pose and particle updates from one force pass |
| Reduced | Generalized acceleration updates | Generalized acceleration and particle updates in each round |

The last cell is a rebuild requirement. The reduced reference rejects particle models
(`solver_nedo_reduced.py:117-120`). Its rigid-only restriction must stay local to the backend.
See the [two-way contact proposal](reduced-particles.md) for this combination.

## 2.2 What the solver shares

`SolverNeDO` owns the physical iterate, force or residual buffers, updates and final state.
Each `NeuralDynamicsOptimizer` owns its features, weights, scales and history.
Use one `NeDOStateData` per solver. Keep the existing method signatures (`nedo/optimizer.py:59-104`).

| Call | When | Effect |
| --- | --- | --- |
| `bind(solver)` | After the selected backend is ready | Prepare model-dependent views and caches. |
| `initialize(data)` | Once before the first proposal of a step | Prepare step constants. |
| `iterate(data, clear_history=first)` | Once per active optimizer per iteration | Read the current inputs and propose a change. Apply the checkpoint's first-iteration policy. |
| `commit(applied)` | After the solver determines the actual change | Store the change in the optimizer's trained history units. |
| `reset(world_mask)` | On explicit reset | Clear history for the selected worlds. |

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
    for k in range(iterations):
        if reduced and particles:
            predict body poses from step-start state and current qacc
        refresh scheduled contacts
        if maximal or particles:
            self._evaluate_forces(...)                  # active position terms, shared contacts once
        if reduced:
            if particles:
                project this round's body reactions into generalized forces
            refresh native reactions and compute the residual with any current particle load
        if rigid_optimizer is active:
            rigid_update = rigid_optimizer.iterate(data, clear_history=(k == 0))
        if particles:
            displacement = particle_optimizer.iterate(data, clear_history=(k == 0))

        if maximal:
            filter and apply the body update with the original truncation rules
            rigid_optimizer.commit(applied body change)
        elif reduced:
            copy qacc into preallocated before buffer
            qacc += rigid_update
            rigid_optimizer.commit(qacc - before)
        if particles:
            filter, apply and truncate the staged displacement
            particle_optimizer.commit(applied particle change)
        update enabled attachment constraints
    if reduced:
        refresh M a and native constraint reactions for integration
```

Position phases follow `solver_nedo.py:549-669`. The reduced steps follow
`solver_nedo_reduced.py:277-289, 329-339, 354-357`.
Keep both proposals ahead of either state update. Finalize particles once and integrate reduced
rigid state once after the loop (`solvers/vbd/solver_vbd.py:3036-3048`, `solver_nedo_reduced.py:218-230`).

**Proposed loop ownership.** `SolverNeDO.step` calls `_solve` once. The existing callback is a reference
for numerical order only. Neither `SolverMuJoCo.step` nor `SolverVBD.step` runs inside this schedule.
Call VBD phases explicitly. In reduced mode call MJWarp's forward stages before the loop and its
integrator once afterward. Refresh the final `M a` and constraint reactions before integration.
The [migration audit](inputs/reduced-step.md) includes the CPU check and remaining dependencies.

**Where particle forces depend on rigid state.** Inertia, elasticity and self-contact use particle data
(`solver_nedo.py:727-795, 1024-1045`). Attachments and body contacts also read body poses and
can produce reaction forces and torques (`solver_nedo.py:884-910, 931-966, 1010-1023`).
Replace the current assumption that any rigid optimizer owns maximal force buffers.
A reduced iteration changes acceleration. It does not automatically produce an updated contact pose.
The [proposed transfer](reduced-particles.md#33-return-the-reaction-to-generalized-coordinates) projects body wrenches at predicted poses once per round.

## 2.5 Checks that distinguish correct schedules

- **Cloth alone.** Run N particle proposals and commits without a rigid optimizer.
- **Maximal body touching cloth.** Verify that both proposals see the same geometry and the shared contact force is evaluated once.
- **Reduced mechanism and independent cloth.** Match two separate reference runs. Check that both optimizers commit once per iteration.
- **Reduced contact or attachment.** Verify which pose the cloth sees and where the reaction goes. Keep this case open until the interaction rule is selected.
- **Every case.** Compare two iterations of inputs, proposals, realized changes and histories. Check final velocities and ensure each active state is finalized once.

## 2.6 Decision for review

For the proposed [reduced step](inputs/reduced-step.md), should the first implementation reuse Newton's
model conversion and state mapping, or also port them into NeDO? Both options put the loop in NeDO.

**Interaction proposal.** Use the [matched predictor and two-way load](reduced-particles.md).
Compute one shared contact load per iteration. Apply both updates directly, preserving existing particle truncation.

## 2.7 Extension for a joint between rigid regions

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

This is a candidate extension of the single-mode design. It does not settle how to partition a
general articulation or represent a moving base.
