# Unified NeDO design

> **Paused design.** The current scope selects one rigid mode per SolverNeDO instance and delegates coupling to Newton. See the [decision log](decisions.md). The mixed-joint design below is retained for reference.

- This chapter defines who can move each body and how all three optimizers take one coupled step.
- Read the [source review](inputs/solver-review.md) for the comparison and [rebuild plan](plan.md) for delivery and tests.
- References use `newton-neural` at `a0099d8`, reduced files at `480fceb` and Newton 1.8.0. The review links the sources.
- Pseudo code shows control flow. A name marked (new) belongs to this proposal.
- Chapter 1 drafted 2026-12-21. Round 1 decisions are in the [review log](decisions.md). No solver code changed.

## 1.1 Intent

Newton passes two states, controls, contacts and a time step to one solver (`solvers/solver.py:1162-1171`).
Maximal rigid and deformable NeDO already read the same forces before either update takes effect (`solver_nedo.py:576-611`).
Reduced NeDO reads a common acceleration residual across whole trees (`reduced.py:264-284, 304-321`).

Use one solver named `SolverNeDO` for maximal rigid, reduced rigid and deformable dynamics.
Every optimizer inherits from `NeuralDynamicsOptimizer` (Anka, 2026-12-21, chat).
The proposed implementation derives the solver from `SolverBase` and gives it one iteration loop.
Choose the coordinates of each enabled joint when constructing the solver.
Preserve the objectives and networks that already work. Adapt the wrapper without retraining.
Use only the generalized reduced optimizer for reduced joints (Anka, 2026-12-21, chat, round 1).
Keep one physical state and one owner for every interaction.
The proposed coupling below is subject to review.

## 1.2 Old and new

| | Today (file:line) | New |
| --- | --- | --- |
| Step owner | VBD calls the phases (`solver_nedo.py:368-371`). MJWarp integrates the reduced result (`solver_nedo_reduced.py:218-230`). | One Newton step owns prediction, detection, iteration, acceptance and export. |
| Coordinates | Body penalties (`nedo/kernels.py:262-275`) or whole native trees (`reduced.py:264-284`). | Select each joint independently, including adjacent joints in one articulation. |
| Objectives | Pose and particle forces (`nedo/optimizer.py:26-54`) and an acceleration residual (`solver_nedo_reduced.py:43-46`). | Preserve both. The solver prepares the physical inputs expected by each optimizer. See [ADR 0001](../../docs/adr/0001-preserve-nedo-objectives.md). |
| Optimizer base | Rigid and deformable optimizers inherit through `LearnedOptimizer` (`nedo/rigid.py:64`, `nedo/deformable.py:117`, `nedo/learned.py:46`). Each reduced tree inherits the base, but its container derives from `nn.Module` (`reduced.py:65-69, 209-215`). | All optimizers share the base. If the solver accepts a collection as an optimizer, the collection must also inherit it. |
| Networks | Two position slots (`solver_nedo.py:286-290`). The generalized reduced network shares weights across joints and worlds (`joint_optimizer.py:22-23`). | Keep existing weights. Batch compatible reduced layouts with the same generalized network. Exclude specialized reduced models. |
| Commit | Bodies and particles commit applied changes (`solver_nedo.py:613-669`). Reduced direct and search paths differ (`solver_nedo_reduced.py:329-357`). | Preserve each path on its original scenes. Define mixed acceptance separately. |

## 1.3 Argument list

Proposed constructor excerpt for the rebuilt public entry point.
The existing detector, material, initialization and scheduling keywords retain their names and defaults (`solver_nedo.py:127-159`).

```
SolverNeDO(
    model: newton.Model,                                   # finalized Newton model
    *,                                                     # keyword only
    iterations: int = 10,                                  # position iterations, mixed schedule open
    integrate_with_external_rigid_solver: bool = False,     # True gives all rigid motion to the caller
    particle_optimizer: NeuralDynamicsOptimizer | None = None,  # packaged deformable weights if needed
    rigid_optimizer: NeuralDynamicsOptimizer | None = None,     # packaged maximal weights for compatible layouts
    reduced_optimizer: NeuralDynamicsOptimizer | None = None,   # generalized reduced optimizer only (new)
    joint_coordinates_type: str | Mapping[int, str] | np.ndarray = "maximal",  # proposed array type
    precision: Precision | str | None = None,               # tf32 on CUDA, fp32 on CPU
    compile: bool | None = None,                            # default on for CUDA
)
```

Anka chose `joint_coordinates_type` with string, dictionary and array inputs (2026-12-21, chat).
Omitting the argument or a dictionary entry selects `"maximal"` (Anka, 2026-12-21, chat). The array representation remains a proposal.
The two new keywords sit with the rigid settings. Keep the existing step signature (`solver_nedo.py:331-340`).
For the three hinges in the [review](inputs/solver-review.md), the last two examples select the same coordinates.

| Form | Example | Resolution |
| --- | --- | --- |
| String | `joint_coordinates_type="reduced"` | Apply to every enabled joint. |
| Dictionary | `joint_coordinates_type={0: "reduced", 2: "reduced"}` | Select by joint ID. Joint 1 defaults to maximal. |
| Array | `joint_coordinates_type=np.array(["reduced", "maximal", "reduced"])` | Entry j selects joint j. |
The proposal uses finalized IDs. Different layouts across worlds may require separate batches.
Copy and validate the selection once before allocating or capturing work.

Require each supplied optimizer to be an instance of `NeuralDynamicsOptimizer`.
The example keeps the existing type check (`solver_nedo.py:323-327`).
One generalized reduced optimizer serves every reduced tree. Separate the weights from per-world and per-tree history.
The wrapper can group matching layouts into separate calls with the same weights.
The exact checkpoint and its native settings must be recorded before parity tests.
Bind only nonempty groups, following `solver_nedo.py:314-328`.
An incompatible optimizer or missing required weights is a construction error.
If a layout cannot be represented faithfully, report the joint IDs and the unsupported boundary.
No silent fallback to another mode or checkpoint.

Keep drives, limits, joint frames and contact material on the Newton model and control (`solver_nedo.py:822-848`, `nedo/kernels.py:740-749`).
The optimizer cannot select the physical coordinates.

## 1.4 Input types

**Joint coordinate selection** (new). Resolve all three forms into the same mode table before binding.

| Member | dtype, shape | Newton counterpart | Meaning |
| --- | --- | --- | --- |
| Dictionary key | int, scalar | Joint index in `sim/model.py:1482-1494` | Final joint ID in [0, J). Reject a non-integer or out-of-range key. |
| Array | str [J] | Joint order in `sim/model.py:1482-1483` | Require one entry per joint including disabled joints. Reject other shapes. |
| Mode | str, scalar | No solver mode in the joint type (`sim/enums.py:174-202`) | Exactly `"maximal"` or `"reduced"`. An unknown mode is an error. |

Read type, enabled flag, parent, child and world (`sim/model.py:1482-1494, 1544-1545, 1562-1563`).
Skip disabled edges. Reject an explicit reduced override on a disabled edge.
Reject cross-world edges except a world anchor or a prescribed global boundary.
With external rigid motion, accept only the default maximal selection and bind particles alone.

**Pose ownership** (Anka, 2026-12-21, chat, round 2 Q3 follow-up).
For a dynamic body, use the enabled tree joint where it is the child.
A maximal or absent incoming joint gives the body one independent pose update.
A reduced incoming joint determines its pose by forward kinematics (FK). Outgoing joints may mix modes.
Loop closures contribute loads only. See the [glossary](../../CONTEXT.md).

A **reduced** edge belongs to the tree.
Require one incoming reduced edge at most per child, no cycles and no prescribed child.
A prescribed parent is a valid boundary. Report the offending joint IDs on failure.
Support revolute, prismatic, ball, fixed and world-root free joints in the target design.
A reduced fixed joint adds no unknown but still transmits a wrench.
Start with maximal enforcement for distance, rod and D6. Reject explicit reduction of these types.
For a loop, leave at least one closing edge maximal. Never choose that edge by traversal order.

A **maximal** edge evaluates its constraints on the two materialized endpoints.
It imposes no kinematic ownership. This also covers a closure between two reduced descendants.
A maximal free joint adds no constraint. Each independent dynamic body owns six pose components.
A world or prescribed body owns none. These rules also cover isolated bodies.

## 1.5 Data structures on the model

The solver owns a read-only `CoordinatePlan` (new) beside the Newton model.
Let J, B and P count joints, bodies and particles across all worlds.
R counts reduced edges, M independent dynamic bodies and A active dynamic particles.

**Joint and body tables**

| Attribute | dtype, shape | Meaning |
| --- | --- | --- |
| mode | uint8 [J] | Disabled, maximal or reduced after resolution. Only maximal edges enter the joint penalty pass. |
| incoming | int32 [B] | Reduced joint that determines the body, or -1. Fill from the child index. |
| root_body | int32 [M] | Independent dynamic bodies in model order. Exclude prescribed and externally integrated bodies. |
| order | int32 [R] | Parent before child for FK. Reverse this order to accumulate loads. Break ties by joint ID. |
| q_start, v_start | int32 [R+1] each | Prefix sums of selected widths from `sim/model.py:1556-1559`. Last entries give Q pose scalars and V tangent components. |
| active_particle | int32 [A] | Active particles with positive mass, as in `nedo/deformable.py:158-160`. |
| block_world | int32 [M+R+A] | Reset group for each entry, with global last as in `nedo/optimizer.py:99-104`. |

**Step buffers** (new). Use separate views for position and acceleration. Shapes below are logical totals across batches.

| Attribute | dtype, shape | Meaning |
| --- | --- | --- |
| body_q, body_qd | float32 [B, 7], [B, 6] | Poses and world center-of-mass twists. Read roots and prescribed bodies, reconstruct descendants (`sim/state.py:132-139`). |
| q, v | float32 [Q], [V] | Gather reduced slices of joint state. Ball has four pose and three tangent components, free has seven and six (`sim/enums.py:218-222`). |
| particle_q | float32 [P, 3] | Include pinned geometry. Only active rows move (`nedo/optimizer.py:36-43`). |
| wrench, particle_force | float32 [B, 6], [P, 3] | World force [N] and torque [N m] about each center of mass, and particle force [N]. Clear before each evaluation. |
| body_delta, particle_delta | float32 [M, 6], [A, 3] | Proposed and realized position updates in separate buffers [m, rad] and [m]. Preserve full network masks and scatter to active rows. |
| qacc, residual, delta_qacc | float32 [V] each | Native acceleration [m/s² or rad/s²], generalized residual [N or N m] and acceleration change. Keep the step-start q and v separate. |
| native_dof | int32 [V] | Map selected degrees of freedom to native batch slots. Exclude any prescribed boundary variables from learned outputs. |
| interaction_owner | uint8 [C] | One evaluator for each of C reserved interaction records. Mask unused slots and exclude duplicate contributions. |

**Agreed division of work** (Anka, 2026-12-21, chat, round 1 Q4).
`SolverNeDO` owns the physical state, collision detection, objective and gradient evaluation, coordinate transforms, acceptance, truncation and integration.
Each `NeuralDynamicsOptimizer` builds features, runs inference, proposes an update and maintains history.
The solver supplies read-only views. The optimizer records the actual change in its trained convention.

**Position views.** Keep inertia, elasticity, maximal joint penalties and their existing signs (`solver_nedo.py:733-814`).
Retain body-frame direction history and particle displacement history (`nedo/rigid.py:212-227`, `nedo/deformable.py:257-265`).

**Reduced view.** Keep the native warm start, mass matrix, smooth terms and constraint residual
(`solver_nedo_reduced.py:43-46, 232-245, 277-289`).
The generalized network reads the same joint masks, connectivity, normalization groups and scale feedback
(`joint_optimizer.py:150-192, 233-258`).
Decode the checkpoint's scale convention once. Preserve direct updates or the configured search on reference scenes
(`solver_nedo_reduced.py:319-357`). The optimizer encodes the realized change for its own history.

**Moving base** (Anka, 2026-12-21, chat, round 2 Q3). For a reduced wrist on a maximal forearm, supply the forearm motion as a boundary condition.
Include base motion in the reduced dynamics. Return the wrist subtree's reaction to the forearm, including inertial effects.
Use consistent joint frames and center-of-mass twists (`sim/articulation.py:366-399`).
Treat the forearm as a single independent body. Never let a second free-root update move it.
For multiple branches, sum their reactions about the forearm center of mass. Count its own inertia once.
If an incoming reduced joint determines the forearm pose, route maximal endpoint loads into the reduced equations.
See [two interface examples and the reaction equations](inputs/interface.md).
The existing complete-tree binding (`reduced.py:264-284`) makes this an engineering question that needs a prototype.

**Mixed rigid contact** (Anka, 2026-12-21, chat, round 2 Q2).
For a reduced hand grasping a maximal box, evaluate each contact once with the NeDO maximal rigid contact model (`solver_nedo.py:1048-1053`).
Let f be the force on the hand at the contact point. Apply the opposite force to the box at that point, including its moment.
Use J at the hand contact point to add Jᵀ f to the reduced generalized forces. Exclude this contact from native MJWarp rows.

**Proposed cloth coupling.** For a cloth contact on the hand, evaluate one contact law and apply opposite forces.
Map the hand wrench to a generalized load using the transpose of the kinematic Jacobian.
Include it once in the reduced equations and exclude that contact from native constraint rows.
The resulting residual still includes native inertia, bias and constraints. A projected force alone cannot replace it.
A trial pose for collision queries comes from scratch integration of the step-start state with the current acceleration.
Only the final accepted integration advances physical time. Export joint and body states from that same result.

## 1.6 Pseudo code

```
_build_plan(model, joint_coordinates_type):                           # new, sim/model.py:1491
    incoming = _empty_incoming(model)                          # start with no claimed children
    for j in model joints:
        mode[j] = _resolve(j, joint_coordinates_type)                # validate ID, type, world and enablement
        if mode[j] == reduced:
            _require_tree_joint(j)                             # closures cannot determine poses
            _claim_child(incoming, j)                          # reject duplicate or prescribed child
    order = _topological_order(incoming)                        # fail on a cycle
    return _pack_blocks(model, mode, incoming, order)            # roots, offsets, masks and optimizer views

step(state_in, state_out, control, contacts, dt, *, observables=None):  # solver_nedo.py:331
    scene = _begin_step(state_in, state_out, control, contacts, dt)    # gather, detect and predict
    for block in blocks:
        block.optimizer.initialize(block.data)                  # seed the step view
    for k in range(iterations):                                 # proposed synchronized mixed schedule
        if has_reduced and has_interfaces:
            _preview_reduced(scene, dt)                         # scratch integration from the step start and FK
        _refresh_contacts_if_due(scene, k)                      # one owner per pair
        if has_interfaces:
            _evaluate_interfaces(scene)                         # clear and scatter paired loads
        if has_reduced:
            _evaluate_acceleration_residual(scene)              # native rows plus boundary loads
            if has_moving_bases:
                _return_base_reactions(scene)                   # transfer subtree reaction exactly once
        if has_maximal or has_particles:
            _evaluate_position_forces(scene)                    # include interface loads and reactions
        for block in blocks:
            proposal[block] = block.optimizer.iterate(block.data, clear_history = (k == 0))
        for block in blocks:
            _stage_native_update(scene, block, proposal[block])  # position or acceleration in scratch space
        _accept_updates(scene)                                  # apply safeguards and measure changes
        for block in blocks:
            block.optimizer.commit(applied[block])              # use the realized change in that block's units
            if block uses rejection resets:
                block.optimizer.reset(rejected world mask)
    _finish_step(scene, state_out, observables)                  # velocities, FK and final contact loads
```

Existing names include `step` (`solver_nedo.py:331-340`) and `initialize`, `iterate`, `commit`, `reset` (`nedo/optimizer.py:79-104`).
All private helpers above are new. Build the plan and bind the block views before the first step.
Keep the block list and launch order fixed after binding. Use device masks for per-world decisions.
When only one objective is active, skip exchange work and preserve that path's own schedule.
The mixed schedule above assumes one proposal per active block per round. F4 is open.

## 1.7 Forks

| Fork | Switch | Options | Ablation entry |
| --- | --- | --- | --- |
| F1. Input forms | closed | Anka, 2026-12-21, chat. Accept a string, dictionary or array. | none |
| F1a. Default | closed | Anka, 2026-12-21, chat. Use maximal for an omitted argument and missing dictionary entries. | Compare sparse and explicit selections. |
| F2. Objectives | closed | Anka, 2026-12-21, chat. Preserve the existing objectives and networks. Adapt the wrapper without training. | Replay native traces. |
| F3. Mixed rigid contacts | closed | Anka, 2026-12-21, chat. Use NeDO maximal and project the reduced force with Jᵀ. | Hand on box. |
| F4. Exchange | Design choice | Exchange loads every iteration or between groups of native iterations. | Compare drift, contact work and time. |
| F5. Moving base | closed | Anka, 2026-12-21, chat. Supply the maximal parent motion to the reduced subtree and return its reaction. | Accelerate the forearm with the wrist unactuated. |

## 1.8 Open questions for the reviewer

1. F4. Should both sides exchange loads after each iteration or after a group of iterations?

Closed in round 1 (2026-12-21). Anka chose multiple objectives, construction-time selection, the generalized reduced optimizer and the division of work in section 1.5.

Closed in round 2 (2026-12-21). Anka chose the keyword `joint_coordinates_type` and all three input forms. Unspecified joints default to maximal. NeDO maximal evaluates mixed rigid contacts. A moving maximal parent receives the reduced subtree reaction.
