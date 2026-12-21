# SolverNeDO core design

Review proposal for the [solver design](refactor.md). Source revisions are listed in the [source review](inputs/solver-review.md).

## 2.1 What one iteration does

Keep one public `SolverNeDO(SolverVBD)`. Let VBD schedule position iterations.
Let the MJWarp callback run the reduced iterations before native integration.
Both use the same optimizer contract. Each solve advances the state exactly once per time step.

| Stage | Maximal and deformable | Generalized reduced |
| --- | --- | --- |
| Start the step | VBD predicts poses and positions and schedules detection. | MJWarp evaluates forward dynamics and initializes acceleration. |
| Evaluate | Compute body and particle forces once at the same iterate. | Evaluate the acceleration residual at the current `qacc`. |
| Propose | Obtain every active proposal before moving a body or particle. | Obtain one `Δqacc` for all participating worlds and trees. |
| Apply | Filter updates. Apply the body change, then the particle change, with the original truncation rules. | Apply directly or search along the direction. Roll back rejected worlds. |
| Record | Each optimizer receives its own applied change. | Commit the realized acceleration change and reset rejected histories. |
| Finish the step | VBD exports requested forces and finalizes velocities. | MJWarp integrates once using the final acceleration. |

The position sequence follows `solvers/vbd/solver_vbd.py:2974-3004, 3036-3048` and `solver_nedo.py:549-669`.
The reduced sequence follows `solver_nedo_reduced.py:218-230, 277-289, 303-357`.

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

## 2.4 Proposed execution inside SolverNeDO

VBD calls the first two methods in order on every iteration, including particle-only scenes.
The reduced callback calls the third method once per step. The pseudocode shows the unfused calculation.
All three methods belong to the same solver. The two schedules never run together.

```
_solve_rigid_body_iteration(...):                       # solver_nedo.py:568-611
    first = self._first_iteration
    if first:
        self._begin_iterations(...)                     # initialize active optimizers once
        self._first_iteration = False
    self._evaluate_forces(...)                          # one shared force evaluation
    if rigid_optimizer is active:
        body_update = rigid_optimizer.iterate(data, clear_history=first)
        filter_body_update(body_update)                 # stage valid dynamic rows
    if particle_optimizer is active:
        displacement = particle_optimizer.iterate(data, clear_history=first)
        filter_particle_update(displacement)            # stage for the next VBD callback
    if rigid_optimizer is active:
        self._apply_rigid_body_update(...)              # apply, truncate and commit body change

_solve_particle_iteration(...):                         # solver_nedo.py:645-669
    if particle_optimizer is inactive:
        return
    save starting particle positions
    add_particle_update(staged displacement)
    self._penetration_free_truncation(...)              # write the accepted positions
    particle_optimizer.commit(current positions - starting positions)
    copy accepted positions to state_out

_solve():                                               # solver_nedo_reduced.py:303-357
    initialize acceleration from native warm start
    rigid_optimizer.initialize(data)
    self._objective()                                   # fill initial residual and cost
    for k in range(iterations):
        save qacc before the update
        delta = rigid_optimizer.iterate(data, clear_history=(k == 0))
        if line_search:
            preserve the original cost and gradient needed for acceptance and history
            self._search(delta)                         # mask invalid trials as in the reference
            self._objective()                           # evaluate trial cost
            restore qacc for rejected worlds
        else:
            qacc += delta
        rigid_optimizer.commit(qacc - saved qacc)
        if line_search:
            rigid_optimizer.reset(rejected worlds)
        self._objective()                               # refresh reactions at the accepted state
```

The position hooks already exist (`solver_nedo.py:549-669`). The proposal moves the reduced reference's
`_solve` into `SolverNeDO` and calls the shared optimizer interface. Keep integration in the enclosing
`_mujoco_warp_step` callback (`solver_nedo_reduced.py:218-230`).
Fused inference must reproduce the same updates and histories without adding a second network evaluation.

## 2.5 Checks that distinguish correct schedules

- **Rigid body touching cloth.** Force both optimizers to propose nonzero updates. Verify both saw the original contact geometry. A particle that reads the updated body sees a different physical problem.
- **Cloth alone.** Run the first VBD hook even when no rigid optimizer exists. Verify one force pass and one particle proposal per iteration.
- **Two reduced worlds.** Shorten a proposal in one world and reject the other. Check the first world's history against the realized acceleration change. Reset only the rejected world. Recompute constraint forces after rollback.
- **Two iterations.** Compare inputs, proposals, applied changes, histories and the final state against the independent references. Count one finalization sequence or native integration per step.

## 2.6 Decision for review

**A, recommended.** Share the optimizer contract and state views. Keep the two iteration schedules above.
VBD remains responsible for mid-step detection and attachments. MJWarp integrates after the acceleration solve.

**B.** Move proposal, application and commit into one `SolverNeDO` iteration method with explicit branches.
VBD and MJWarp would both call it. The VBD integration must still preserve the particle callback and attachment ordering.
This adds a shared control point and requires additional checks for phase order and duplicate writes.
