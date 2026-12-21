# Unified NeDO design

- This chapter defines who can move each body and how all three optimizers take one coupled step.
- Read the [source review](inputs/solver-review.md) for the comparison and [rebuild plan](plan.md) for delivery and tests.
- References use `newton-neural` at `a0099d8`, reduced files at `480fceb` and Newton 1.8.0. The review links the sources.
- Pseudo code shows control flow. A name marked (new) belongs to this proposal.
- Chapter 1 drafted 2026-12-21. Anka confirmed the solver name and optimizer base class. The remaining choices are proposals. No solver code changed.

## 1.1 Intent

Newton passes two states, controls, contacts and a time step to one solver (`solvers/solver.py:1162-1171`).
Maximal rigid and deformable NeDO already read the same forces before either update takes effect (`solver_nedo.py:576-611`).
Reduced NeDO reads a common acceleration residual across whole trees (`reduced.py:264-284, 304-321`).

Use one solver named `SolverNeDO` for maximal rigid, reduced rigid and deformable dynamics.
Every optimizer inherits from `NeuralDynamicsOptimizer` (Anka, 2026-12-21, chat).
The proposed implementation derives the solver from `SolverBase` and gives it one iteration loop.
Choose the coordinates of each enabled joint when constructing the solver.
Compile that choice into independent body poses, reduced joint coordinates and particle positions.
Materialize one scene, evaluate its loads once, and let every optimizer read that same scene.
Apply their proposals together and record only the motion that took effect.

## 1.2 Old and new

| | Today (file:line) | New |
| --- | --- | --- |
| Step owner | VBD calls the phases (`solver_nedo.py:368-371`). MJWarp integrates the reduced result (`solver_nedo_reduced.py:218-230`). | One Newton step owns prediction, detection, iteration, acceptance and export. |
| Coordinates | Body penalties (`nedo/kernels.py:262-275`) or whole native trees (`reduced.py:264-284`). | Select each joint independently, including adjacent joints in one articulation. |
| Objective | Pose and particle forces (`nedo/optimizer.py:26-54`) or an acceleration residual (`solver_nedo_reduced.py:43-46`). | Use the implicit position residual for all blocks. Pull body loads back to the independent coordinates. |
| Optimizer base | Rigid and deformable optimizers inherit through `LearnedOptimizer` (`nedo/rigid.py:64`, `nedo/deformable.py:117`, `nedo/learned.py:46`). Each reduced tree inherits the base, but its container derives from `nn.Module` (`reduced.py:65-69, 209-215`). | All optimizers share the base. If the solver accepts a collection as an optimizer, the collection must also inherit it. |
| Networks | Two solver slots (`solver_nedo.py:286-290`) and a native tree collection (`reduced.py:264-284`). | Bind one optimizer per nonempty coordinate family. Each keeps its own graph, scale and history rules. |
| Commit | Bodies and particles commit separately (`solver_nedo.py:613-669`). Reduced search can roll back (`solver_nedo_reduced.py:341-352`). | Validate a coupled trial before any history changes. Reject by world and restore the accepted scene. |

## 1.3 Argument list

Proposed constructor excerpt for the rebuilt public entry point.
The existing detector, material, initialization and scheduling keywords retain their names and defaults (`solver_nedo.py:127-159`).

```
SolverNeDO(
    model: newton.Model,                                   # finalized Newton model
    *,                                                     # keyword only
    iterations: int = 10,                                  # proposals per physical step
    integrate_with_external_rigid_solver: bool = False,     # True gives all rigid motion to the caller
    particle_optimizer: NeuralDynamicsOptimizer | None = None,  # packaged deformable weights if needed
    rigid_optimizer: NeuralDynamicsOptimizer | None = None,     # packaged maximal weights for compatible layouts
    reduced_optimizer: NeuralDynamicsOptimizer | None = None,   # explicit for any moving reduced DOF (new)
    joint_coordinates: str | Mapping[int, str] = "maximal",     # scalar or sparse final joint IDs (new)
    precision: Precision | str | None = None,               # tf32 on CUDA, fp32 on CPU
    compile: bool | None = None,                            # default on for CUDA
)
```

The two new keywords sit with the rigid settings. Keep the existing step signature (`solver_nedo.py:331-340`).
Use `joint_coordinates={0: "reduced", 1: "maximal", 2: "reduced"}` for the chain in the [review](inputs/solver-review.md).
A scalar applies to all enabled joints. In a map, an omitted ID means maximal.
Use IDs from the finalized model. Replicated worlds can select different modes.
Copy and validate the selection once before allocating or capturing work.

Require each supplied optimizer to be an instance of `NeuralDynamicsOptimizer`.
The example keeps the existing type check (`solver_nedo.py:323-327`).
Whether a reduced optimizer covers one tree or several remains open.
Bind only nonempty groups, following `solver_nedo.py:314-328`.
An incompatible optimizer or missing required weights is a construction error.
The explicit optimizer rule also applies to a mixed root graph without compatible packaged weights.
No silent fallback to another mode or checkpoint.

Keep drives, limits, joint frames and contact material on the Newton model and control (`solver_nedo.py:822-848`, `nedo/kernels.py:740-749`).
The optimizer cannot select the physical coordinates.

## 1.4 Input types

**Joint coordinate selection** (new). Use ordinary strings and a mapping.

| Member | dtype, shape | Newton counterpart | Meaning |
| --- | --- | --- | --- |
| key | int, scalar | Joint index in `sim/model.py:1482-1494` | Final joint ID in [0, J). Reject a non-integer or out-of-range key. |
| value | str, scalar | No solver mode in the joint type (`sim/enums.py:174-202`) | Exactly `"maximal"` or `"reduced"`. An unknown mode is an error. |

Read type, enabled flag, parent, child and world (`sim/model.py:1482-1494, 1544-1545, 1562-1563`).
Skip disabled edges. Reject an explicit reduced override on a disabled edge.
Reject cross-world edges except a world anchor or a prescribed global boundary.
With external rigid motion, accept only the default maximal selection and bind particles alone.

A **reduced** edge computes its child by forward kinematics (FK).
Require one incoming reduced edge at most per child, no cycles and no prescribed child.
A prescribed parent is a valid boundary. Report the offending joint IDs on failure.
Support revolute, prismatic, ball, fixed and world-root free joints in the target design.
A reduced fixed joint adds no unknown but still transmits a wrench.
Start with maximal enforcement for distance, rod and D6. Reject explicit reduction of these types.
For a loop, leave at least one closing edge maximal. Never choose that edge by traversal order.

A **maximal** edge evaluates its constraints on the two materialized endpoints.
It imposes no kinematic ownership. This also covers a closure between two reduced descendants.
A maximal free joint adds no constraint. A dynamic body without an incoming reduced edge owns six pose components.
A world or prescribed body owns none. These rules also cover isolated bodies.

## 1.5 Data structures on the model

The solver owns a read-only `CoordinatePlan` (new) beside the Newton model.
Let J, B and P count joints, bodies and particles across all worlds.
R counts reduced edges, M independent dynamic bodies, A active dynamic particles and W reset groups including the global group.

**Joint and body tables**

| Attribute | dtype, shape | Meaning |
| --- | --- | --- |
| mode | uint8 [J] | Disabled, maximal or reduced after resolution. Only maximal edges enter the joint penalty pass. |
| incoming | int32 [B] | Reduced joint that determines the body, or -1. Fill from the child index. |
| root_body | int32 [M] | Independent dynamic bodies in model order. Exclude prescribed and externally integrated bodies. |
| order | int32 [R] | Parent before child for FK. Reverse this order to accumulate loads. Break ties by joint ID. |
| q_start, v_start | int32 [R+1] each | Prefix sums of selected widths from `sim/model.py:1556-1559`. Last entries give Q pose scalars and V tangent components. |
| active_particle | int32 [A] | Active particles with positive mass, as in `nedo/deformable.py:158-160`. |
| block_world | int32 [M+R+A] | Reset and acceptance group for each entry, with global last as in `nedo/optimizer.py:99-104`. |

**Step buffers** (new). Keep accepted and trial copies of independent state and materialized geometry.

| Attribute | dtype, shape | Meaning |
| --- | --- | --- |
| body_q, body_qd | float32 [B, 7], [B, 6] | Poses and world center-of-mass twists. Read roots and prescribed bodies, reconstruct descendants (`sim/state.py:132-139`). |
| q, v | float32 [Q], [V] | Gather reduced slices of joint state. Ball has four pose and three tangent components, free has seven and six (`sim/enums.py:218-222`). |
| particle_q | float32 [P, 3] | Include pinned geometry. Only active rows move (`nedo/optimizer.py:36-43`). |
| wrench, particle_force | float32 [B, 6], [P, 3] | World force [N] and torque [N m] about each center of mass, and particle force [N]. Clear before each evaluation. |
| load, proposal, applied | float32 [6 M + V + 3 A] each | Separate body, joint and particle slices. Loads are forces or torques. Changes are meters or radians. |
| accepted | bool [W] | Per-world trial result. Keep the old scene and clear affected history on failure. |

Use the host joint frames and twist convention (`sim/articulation.py:366-399`).
For each reduced child, project its accumulated wrench onto the joint motion axes at the same reference point.
Add the wrench to the parent with the moment shift `(child_com - parent_com) cross force`.
Stop at prescribed boundaries. A movable root receives the whole subtree load.
This implements the transpose of FK without a dense Jacobian.
Evaluate reduced drives, limits and actuation directly in joint space once. Include body inertia once per physical link.
A reduced optimizer receives the negative of its load if it requests a positive gradient.
Each block pairs a read-only view of its rows with a `NeuralDynamicsOptimizer`. Its view tracks the accepted scene. The first-iteration flag selects the configured history policy
(`nedo/learned.py:268-274`). Each block stages any changes to its history until commit.

Read reduced joint slices and independent body poses as authoritative at step start.
After acceptance, derive velocities from the step-start and final coordinates, using rotation differences for angular motion.
Run FK with those velocities. Export both representations.
Recover maximal joint diagnostics from relative endpoint motion in scratch space, preserving reduced slices.
A whole-articulation inverse pass could overwrite them (`sim/articulation.py:1031-1048`).

## 1.6 Pseudo code

```
_build_plan(model, joint_coordinates):                           # new, sim/model.py:1491
    incoming = _empty_incoming(model)                          # start with no claimed children
    for j in model joints:
        mode[j] = _resolve(j, joint_coordinates)                # validate ID, type, world and enablement
        if mode[j] == reduced:
            _claim_child(incoming, j)                          # reject duplicate or prescribed child
    order = _topological_order(incoming)                        # fail on a cycle
    return _pack_blocks(model, mode, incoming, order)            # roots, offsets, masks and optimizer views

step(state_in, state_out, control, contacts, dt, *, observables=None):  # solver_nedo.py:331
    scene = _begin_step(state_in, state_out, control, contacts, dt)    # gather, detect and predict
    for block in blocks:
        block.optimizer.initialize(block.data)                  # seed the step view
    for k in range(iterations):
        _refresh_contacts_if_due(scene, k)                      # use accepted geometry
        _evaluate_loads(scene)                                  # clear buffers and count each interaction once
        for j in reversed(order):
            _project_and_transfer(j, scene)                     # joint load and parent wrench
        for block in blocks:
            proposal[block] = block.optimizer.iterate(block.data, clear_history = (k == 0))
        for world in worlds:
            fraction = 1
            accepted[world] = False
            for attempt in range(trial_budget):
                trial = _retract(scene, proposal, world, fraction)   # change independent coordinates only
                for j in order for this world:
                    _place_child(trial, j)                      # FK from the trial parent
                if _feasible(scene, trial, world):               # finite and within swept motion bounds
                    accepted[world] = True
                    break
                fraction = fraction / 2
            if accepted[world]:
                applied[world] = _difference(trial, scene, world)
                _accept(scene, trial, world)                     # replace all blocks together
            else:
                applied[world] = 0                              # keep accepted state
        for block in blocks:
            block.optimizer.commit(applied[block])              # encode actual change
            block.optimizer.reset(rejected world mask)          # clear history where accepted is false
    _finish_step(scene, state_out, observables)                  # velocities, FK and final contact loads
```

Existing names include `step` (`solver_nedo.py:331-340`) and `initialize`, `iterate`, `commit`, `reset` (`nedo/optimizer.py:79-104`).
All private helpers above are new. Build the plan and bind the block views before the first step.
The world loop denotes device masks. The schedule uses preallocated buffers and no host decisions on device values.
Use a fixed positive trial budget. Mask later attempts after a world succeeds. Recompute FK after scaling.
Clipping a descendant in world space would break its joint.

## 1.7 Forks

| Fork | Switch | Options | Ablation entry |
| --- | --- | --- | --- |
| F1. Selection | `joint_coordinates` | Proposed scalar or sparse final IDs. A builder attribute would follow world replication. | Replicate a chain and change one replica. |
| F2. Common physics | Design choice | Proposed position residual requires reduced training. An acceleration formulation would instead change both existing position optimizers. | Compare single-hinge loads, coupled contact error and retraining cost. |
| F3. Acceptance | Design choice | Proposed world mask keeps coupled motion consistent. Contact-connected groups can spare unrelated objects. | Inject one invalid wrist proposal in a world with two robots. |

## 1.8 Open questions for the reviewer

1. For F1, is selecting by finalized joint ID enough, or should the builder also carry a default through replication?
2. For F2, should the rebuild use the position residual and train a reduced optimizer for it?
3. For F3, is rejection of the whole affected world acceptable for the first implementation?
