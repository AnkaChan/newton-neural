# What the three solvers can share

> Phase one uses only the maximal and deformable references. Reduced and mixed joints are deferred. See the [current scope](../decisions.md).

This review compares source at two commits. It makes no performance claims.

- [Maximal rigid and deformable](https://github.com/AnkaChan/newton-neural/tree/a0099d8d2faeb7fc177c76e8a40367f9f275c210/newton_neural/_src) come from `ankac/nedo-solver` at `a0099d8`. Its public surface exports one solver and two trained optimizers (`newton_neural/nedo.py:18-24`).
- [Reduced rigid](https://github.com/AnkaChan/newton-neural/blob/480fcebca08ed498bf958da9eed2553215b788a3/newton_neural/_src/solvers/solver_nedo_reduced.py#L74) comes from `ankac/nedo-g2-sender-1221` at `480fceb`. Use that revision for `solver_nedo_reduced.py`, [reduced.py](https://github.com/AnkaChan/newton-neural/blob/480fcebca08ed498bf958da9eed2553215b788a3/newton_neural/_src/nedo/reduced.py#L264), [joint_optimizer.py](https://github.com/AnkaChan/newton-neural/blob/480fcebca08ed498bf958da9eed2553215b788a3/scripts/alphanist/joint_optimizer.py#L150), [g2_inference.py](https://github.com/AnkaChan/newton-neural/blob/480fcebca08ed498bf958da9eed2553215b788a3/scripts/alphanist/g2_inference.py#L291), [embodied.py](https://github.com/AnkaChan/newton-neural/blob/480fcebca08ed498bf958da9eed2553215b788a3/scripts/alphanist/embodied.py#L106) and `test_nedo_reduced.py`.
- Newton 1.8.0 is the locked host (`uv.lock`, package `newton`). Paths starting with `sim/` or `solvers/vbd/` refer to its `newton/_src/` directory.

## Compare one iteration

| Contract | Maximal rigid | Reduced rigid | Deformable |
| --- | --- | --- | --- |
| Independent variable | Body center of mass and orientation. The update has six components in world space (`nedo/kernels.py:429-450`). | Generalized acceleration. The final integration runs after all learned iterations (`solver_nedo_reduced.py:218-230, 329-339`). | Particle position. Displacement passes through truncation (`solver_nedo.py:645-669`). |
| Physics input | World force and torque about the center of mass, with the negative gradient sign (`nedo/optimizer.py:44-54`). | Positive residual `M a - smooth - constraint`, refreshed from native rows (`solver_nedo_reduced.py:43-46, 232-245`). | Particle forces include inertia, elements, attachments and contact (`solver_nedo.py:733-781, 887-916`). |
| Graph and scale | Enabled non-free body pairs. Group by world or object (`nedo/rigid.py:102-127`). | Complete native trees in joint order (`reduced.py:264-284`). G2 masks six slots and groups real degrees of freedom by tree and unit (`joint_optimizer.py:155-192`). | Element edges and rest frames. Group active, positive-mass nodes by world or object (`nedo/deformable.py:150-180`). |
| History | Transport prior vectors. Store the applied direction in the body frame (`nedo/rigid.py:167-174, 212-227`). | The direct update normalizes the realized acceleration change by the checkpoint scale (`solver_nedo_reduced.py:329-339, 354-357`, `embodied.py:139-152`). | Store the actual displacement in the world frame after masking (`nedo/deformable.py:257-265`). |
| Coupling | Both proposals read one force evaluation (`solver_nedo.py:576-611`). | The native solve couples trees. It rejects particle models (`solver_nedo_reduced.py:74-85, 117-120`, `test_nedo_reduced.py:157-184`). | A soft contact reads the body and particle geometry in one kernel (`nedo/kernels.py:727-766`). |

## What survives the rebuild

1. **One schedule.** Bind topology and buffers, initialize step views, evaluate all residuals, propose from one snapshot, apply a feasible change, commit the realized change and reset selected worlds. The small interface already expresses most of this (`nedo/optimizer.py:59-104`, `reduced.py:292-342`). The solver owns time and applies the updates. Each optimizer owns its feature encoding and history.
2. **One physical interaction per pair.** The current joint pass visits all joints and has a separate distance pass (`solver_nedo.py:812-862`). The new plan must filter by enforcement method before evaluation. A reduced hinge removes five motions geometrically. Adding those five penalty rows again would duplicate enforcement. A drive or limit on the remaining motion still contributes once.
3. **One body view for geometry.** Both coordinates can supply the world poses used in collision and attachment calculations (`solver_nedo.py:887-912`, `nedo/kernels.py:750-762`). Reduced descendants need the transpose of the same kinematic map to return those loads to their coordinates and movable root.
4. **Separate learned representations.** The current reduced path can convert a displacement scale to acceleration with the time step squared (`solver_nedo_reduced.py:319-337`). That conversion cannot change a penalty force into a native constraint residual. The fused G2 path also assumes 13 nodes and 33 degrees of freedom (`g2_inference.py:291-308`). Reuse its masking and pooling ideas. Gate every checkpoint on the objective, units and topology it saw in training.
5. **Explicit ownership.** The VBD host calls distinct solve phases in sequence (`solvers/vbd/solver_vbd.py:2993-3004`). The reduced host replaces a private MJWarp step (`solver_nedo_reduced.py:145-153`). Calling both steps would give two integration owners and two sets of contact reactions. Retain each host as a reference during development.

## A case that exposes the difference

Use the three revolute joints in `test_nedo.py:146-171`. Choose reduced at the shoulder, maximal at the elbow and reduced at the wrist.
The shoulder determines the upper arm from the world. The forearm has an independent pose.
The wrist determines the hand from the forearm. There are eight independent rigid tangent components, one plus six plus one.
One elbow evaluation loads the upper arm and forearm. A hand contact also loads the forearm through the wrist.
A solver that partitions only by articulation cannot represent this choice. A solver that updates the hand pose independently can violate the wrist.

## Round 1 clarification on the generalized reduced optimizer

The shared network in the reduced reference uses one parameter set across joints and worlds (`joint_optimizer.py:22-23, 71-80`).
It keeps layout and history per tree. A tree entry does not imply a separately trained robot network.
The reference reads checkpoint-specific scale units and feedback options (`joint_optimizer.py:40-61`).
The solver converts the realized acceleration change to the expected history units (`solver_nedo_reduced.py:319-337, 354-357`).

The shared network still calls the batched binding (`joint_optimizer.py:150-155`, `embodied.py:106-113`).
That binding checks complete native trees (`reduced.py:264-284`).
The current wrapper cannot simply skip a joint in the middle of the native tree.
This is a binding and dynamics problem. The design keeps the weights fixed and tests candidate wrappers against the reference.
The pinned source identifies the shared architecture. It does not select a particular trained checkpoint for release.
