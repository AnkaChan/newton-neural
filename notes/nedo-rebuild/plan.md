# Implementation plan for SolverNeDO

[Solver interface](refactor.md) · [Forces and optimizers](force-optimizer.md) · [Design decisions](decisions.md)

Deliver a single solver for maximal rigid bodies and deformable particles.
A rigid chain, cloth and a box touching cloth must all run through
`SolverNeDO.step()` with the same iteration rules.

## 1. Models and checkpoints

Use one model per scene. Bind one optimizer for each active role. Treat the
trained weights, feature layouts, history units and step scales as fixed inputs.
The [optimizer specification](force-optimizer.md#25-data-structures) defines how
to construct the network inputs and interpret the outputs.

| Packaged checkpoint | SHA-256 |
| --- | --- |
| `nedo_rigid.pt` | `1fd90fe10844e9aa858500e9fa2243c9273fc727d7dcd8e10f8027f074fad4be` |
| `nedo_deformable.pt` | `996f533c008d34505de1a81e0e2b02581ab55c5fdf078156def78f7103ef2e2d` |

Record device, precision, seed, time step, initialization and iteration count
with every numerical test. Use small scenes with known loads to check signs,
units and frame transformations independently of network inference.

## 2. Implementation sequence

1. **Define the public API.** Implement `SolverNeDO(SolverVBD)` and the
   `NeuralDynamicsOptimizer` contract. Export the solver and optimizers through
   `newton_neural.nedo`. Keep `NeDOStateData` and `LearnedOptimizer` internal.
   Check the [public signatures](refactor.md#11-public-interface) against
   Newton 1.8.0, including parameter order, keyword-only arguments and defaults.
2. **Build the step.** Implement [the iteration loop](refactor.md#16-pseudo-code)
   using two test optimizers that return known changes. Verify the call order
   and buffer ownership before adding network inference. Isolate private Newton
   imports in `vbd_access.py`. Report the installed Newton version if a required
   method or field is unavailable.
3. **Assemble forces.** Implement inertia, elements, joints and interaction
   kernels. Test each term in isolation. Then test both sides of one contact
   and one attachment. Add collision schedules, filtering and truncation.
4. **Integrate the networks.** Implement shared inference and history utilities
   in `LearnedOptimizer`. Implement feature packing, update decoding and
   `commit` separately in `NeDORigid` and `NeDODeformable`. Verify checkpoint
   hashes in tests and tensor shapes at load time. Run two rounds to exercise
   history.
5. **Complete the lifecycle.** Implement masked reset, model refresh, contact
   observables and CUDA capture. Verify independent solver instances and
   document the supported scene types.

## 3. Verification

| Case | Acceptance check |
| --- | --- |
| Scene options | Set `model.vbd.max_solver_iterations` to 7. Expect 7 for omission and `None`, 3 for an explicit 3, and 10 when no scene count is provided. Check all four joint fields with explicit and scene values. |
| Positive iteration counts | Run setup and finalization once. Count one force pass and one proposal and commit per active optimizer per round. |
| Explicit zero | Verify no optimizer calls. Seed the output particle positions with a distinct value and check that the iteration loop performs no position write. |
| Contacts and observables | Check owned and caller-supplied buffers. Reject a second buffer, body-pair-reduced contact records and observables from another solver. Verify `step` returns `None` and writes `contact_f` in rigid then soft order. |
| Rigid chain | Verify joint drives, limits, distance constraints and torque about each center of mass. Check rotation of history vectors. |
| Cloth alone | Load only particle weights. Test pinned vertices, elasticity, damping and self-contact. |
| Body and cloth | Both proposals read identical geometry. A contact produces equal and opposite forces and the correct moment about a common point. |
| Attachments | Initialize penalties once per step. Check finite stiffness with damping and hard attachments with the computed penalty. Evaluate forces once per round without multiplier updates. |
| External rigid motion | Read supplied poses and advance particles without writing body motion. Reject attachments and rigid-soft DAT in this mode. |
| Truncation | Both commits follow both writes. Rigid history stores the applied direction and particle history stores actual displacement. A zero update still commits. |
| Nonfinite values | Filter invalid changes and restart affected history groups. Verify unrelated groups continue. |
| Multiple worlds and solvers | Interleaved execution matches isolated runs. Reset one world and verify the others retain their histories. |
| Collision schedules | With `contact_matching="latest"`, rigid `ITERATIONS` and frequency 2, expect three detections over four rounds. Reject disabled matching for this schedule. Evaluate forces every round. Reject incompatible self-contact and rigid-soft DAT schedules. |
| Reset and refresh | Check `solver.reset(state, world_mask=mask, flags=0)`. Verify `notify_model_changed(flags)` rebinds active optimizers and requires a fresh warm-up. |

For a numerical failure, inspect forces, packed features, network directions,
scales, applied changes and histories in order. Check the first differing
quantity before comparing final trajectories.

## 4. Execution and performance

Run the CPU suite. On CUDA, compare eager execution with caller-captured replay
after warm-up. Check for host synchronization, allocations during replay and
memory growth across resets. Report compilation time, inference time and total
step time separately for each scene. Include the environment and tolerances.

## Future plan

The first release covers maximal bodies and particles. The following extensions have separate design and validation work.

### Generalized reduced dynamics

Use a generalized joint network to propose increments in acceleration.
Select one rigid coordinate mode per instance through the rigid optimizer.
NeDO owns model, state, control and contact conversion. Use individual MJWarp
functions for the required dynamics and integration stages.

For contact with particles, predict a body pose from the step-start state and
the current acceleration. Evaluate the contact once. Apply the particle force
and project the opposite body wrench into generalized coordinates with
`Jᵀ`. Refresh the acceleration residual each round and integrate once after
the loop.

### Coupling through a joint

For a compliant joint between a reduced tree and a maximal body, evaluate one
wrench w at the joint. Express both endpoint loads in a common frame. Apply
`J_mᵀ w` on the maximal side and `−J_rᵀ w` on the reduced side. Include the
lever arm once. Give each body one pose owner and evaluate drives and limits
once. An ideal hinge also requires a constraint reaction to hold its anchors
together. Test a passive hinge under a transverse load for anchor drift, free
rotation and balanced reactions.

Study moving bases, articulation partitioning and exchange between solver
instances separately. ALM is also outside the first release.
