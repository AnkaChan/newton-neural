# NeIO in newton-neural: decisions

Record of the design of `notes/neio/neio.md`. The rulings M1 to M21 were taken in a chat session on 2026-12-01, one question at a time, before the chapters were written. The option names in the table are the names after review round 2 (`scale_by`, `contact_penalty`). Later decisions come from the review of the pull request.

## Requirements (Anka, 2026-12-01, chat)

- R1. Move NeIO to newton-neural and reuse the infrastructure of newton-neural as much as possible: the solver base, the network backend, the checkpoint management.
- R2. The constructor is as consistent with the API of `SolverVBD` as possible.
- R3. The solver offers only what it supports. A parameter that both solvers have keeps the `SolverVBD` name.
- R4. The default works: `SolverNeIO(model)` with no other argument steps a model.
- R5. A Newton scene is never changed to suit NeIO. NeIO adapts.

## Decision table

| ID | Item | Where | Decision |
|---|---|---|---|
| M1 | Target repository | header | newton-neural |
| M2 | Base class | 1.1, 1.7 | `SolverNeIO` derives from `SolverVBD`. The alternative, a solver on `SolverBase` that imports the functions and kernels, rewrites the setup and the step loop. |
| M3 | Inference with Warp kernels | 2.2 | After the first pull request |
| M4 | Parts of the Newton 1.8 step that NeIO lacks | 3.1 | Each gets a term or an error: attachments (M10), contact force observable and tendons (M11) |
| M5 | Where the weights live | 2.5 | Inside the package, in the newton-neural checkpoint format, one rigid file and one deformable file |
| M6 | Rigid weights | 2.5 | The current network is a placeholder. A retrained network replaces it later. |
| M7 | Default weights | 1.3, 2.3 | The files of the package are the default. `checkpoint` of an optimizer overrides. `repr` names the file and its training step. |
| M8 | Public classes | 2.3 | Solver, optimizer base class, the two optimizers and the network are public. A user can pass an own optimizer object. |
| M9 | Name of the base class | 2.2 | `NeuralIntrinsicOptimizer`, spelled out |
| M10 | Particle-body attachments | 3.6 | Finite stiffness: plain penalty with the authored stiffness and the damping term of `SolverVBD`. Hard attachment: a spring with the penalty value `SolverVBD` computes, no multipliers. |
| M11 | Tendons, contact force observable | 3.2, 3.6 | Tendons in a later pull request, an error at construction until then. `contact_f` is one wrench per contact record from NeIO's contact law at the final iterate. |
| M12 | Speed options | 1.3 | `precision` and `compile` as solver arguments. `precision` takes the four values of the host, default `tf32`. `use_cuda_graph` was part of the first form and was removed in review round 3. |
| M13 | Proof of the migration | 1.7, 2.7, 3.7 | Unit tests, stored parity references, and a rerun of the demo scenes with `fp32` and `tf32`, plus one column with the port's defaults |
| M14 | Optimizer selection | 1.3, 2.3 | Objects only. `None` loads the weights of the package. A side that the model does not have loads no weights. |
| M15 | Defaults | 2.7, 3.7 | Start of the iterate: adaptive. History at step start: clear. Unchanged: normalisation group, joint stiffness, contact damper. |
| M16 | Form of the adaptive start | 3.6 | Option (d) of the VBD paper. Open: bodies, other external forces, first step (questions 1 to 3). |
| M17 | Examples | not in the chapters | The nine demo scenes of the port become examples. A later pull request runs Newton's own examples with NeIO. |
| M18 | Constructor | 1.3 | Order, names, defaults and `None` meanings of `SolverVBD` (R2). Exception from review round 2: `iterations` is a plain 10. |
| M19 | `SolverVBD` keywords of parts NeIO lacks | 1.3 | Not in the signature (R3) |
| M20 | Imports from `newton._src` | 1.1, 1.7 | Import, in one module with a version error, as newton-neural does for `SolverMuJoCo`. No upper bound on the Newton version. |
| M21 | Process | this file | Design chapter first, review in pull request threads, code from the agreed chapter |

## Facts behind the decisions

- Newton 1.8.0 against the port's Newton: all 18 imported names exist. One has a new argument (`evaluate_joint_force_hessian`: `joint_angle_prev`). `SolverVBD.step` has the new keyword `observables`. `SolverVBD.__init__` lost three keywords and gained four. All 34 base attributes that NeIO reads exist.
- `SolverVBD` of Newton 1.8.0 has no adaptive start. Particles and bodies start at the full inertial target.
- A copy of the 18 imported names would be about 2,900 lines, of which the joint evaluator is about 2,000. `TriMeshCollisionInfo` cannot be copied, because `SolverVBD` fills that type.
- NeIO on the CPU, first run with the port: 18 of 20 unit tests pass. One needs a CUDA graph. One fails (a box at rest with margin 0 moves at 0.11 m/s, limit 0.05 m/s); the cause is not diagnosed.
- Not measured: the effect of `tf32` on NeIO, the adaptive start with the current networks, the size of a converted checkpoint.

## Decisions taken in review

- 2026-12-01, Anka, chat, round 1. Question: why does the solver keep the velocities of the previous step, which `SolverVBD` does not have? Facts: the adaptive start needs the acceleration of the last step, so two velocities; a `State` holds one; `SolverVBD` keeps no older velocity. Decision: compute the share `s` as the last action of the current step, when the start velocity and the new velocity both exist, and store `s`, one number per node. Take care that the velocity of `state_in` is not overwritten before that; where it is, save it. Facts for that: `SolverVBD` only reads `state_in.particle_qd` during the step; it overwrites `state_in.body_qd` in its start phase, and the port already saves a copy. Effect on the chapter: `_particle_qd_prev`, `_body_qd_prev` and `_start_rebaseline_mask` of the first draft are replaced by `_particle_gravity_share` and `_body_gravity_share` (1.5, 1.6). Closes the fork "History for the adaptive start". Anka prefers no implicit internal variables; the forms that rely on the inertial target of the last step and on the last `dt` were withdrawn.
- 2026-12-01, Anka, pull request, round 2 (eight comments on commit b8051f0).
  - `iterations`: the default is a plain 10, not `None` with the scene value. Claude's reading of the comment; closes the fork "`iterations` default" (1.7).
  - The trailing comments of the argument list must explain the argument. All comments of 1.3 and 2.3 are rewritten: what the argument is, its unit, and the meaning of each value.
  - `contact_law` is renamed `contact_penalty` (1.2, 1.3).
  - An optimizer object with parameters and no `checkpoint` uses the weights of the package. This was the rule of the draft; 1.3 and 2.3 now say it with an example.
  - `group_by` is renamed `scale_by` (2.2, 2.3); closes the fork "Name of the group option" (2.7).
  - `history_at_step_start` is temporary. It is removed after the ablation, and the chosen behaviour stays (2.2, 2.3, 2.7).
  - Pseudo code: the first draft wrote `step` as one call into a wrapper and left the step inside `SolverVBD.step`, so the main logic was hidden. The document now has three chapters with one block each: 1.6 the whole step, the two iteration methods and the force pass; 2.6 the iteration of the two optimizers, the network and the history; 3.6 the adaptive start and the terms for Newton 1.8. The record and replay of the CUDA graph, which `use_cuda_graph` asks for, is written as the branch at the head of `step`.
- 2026-12-01, Anka, chat, round 3. Question on the head of `step` in 1.6: why does the solver record and replay a graph; the solver should not be in charge of capturing, it should make sure that a step is capturable, at least after the first call; that is the logic of Newton. Facts: there is no technical need. The draft followed `SolverNeRD`, which has `use_cuda_graph` and a graph cache. The port's step is capturable by the caller today. One real point of the host's helper stays valid: torch temporaries inside a capture must come from a private memory pool. Decision: the caller captures, as in Newton. `use_cuda_graph` is removed from the constructor (exception to the host's convention of three speed options). The step uses the record path of the host's helper with its graph cache turned off. Closes the fork "`dt` and the recorded graph" and the open question of 1.8.
- 2026-12-02, Anka, pull request, round 4 (one comment on commit 124652d, on `scale_by` of `NeIODeformable`). Comment: the value should be called object; does the code analyse connected components; an object that an `add_soft_*` method adds can contain several components. Facts: yes, the port finds connected pieces by union-find over the triangle, tet and spring edges, so it splits an object with several parts and joins two objects that a spring connects. Newton 1.8 records each cloth and each tet body as an object with a particle range (`Model.surface_particle_start`, `surface_particle_end`, `volume_particle_start`, `volume_particle_end`, marked experimental), one per `add_cloth_grid`, `add_cloth_mesh`, `add_soft_grid`, `add_soft_mesh` call and per cloth prim of a USD import. Decision: the value is `"object"` and the group is the Newton object, read from the model (2.2, 2.3, 2.5, 2.6). Open: the group of a particle that is in no object (`add_particle`, `add_particles`, `add_particle_grid`, elements added one by one); the draft keeps the connected piece for these (question 2 of 2.8). The nine demo scenes keep their groups: each deformable is one grid from one call, and no spring joins two objects. Not verified: how the training formed its groups; which of Newton's examples change.
- 2026-12-02, Anka, chat, round 4 follow-up. Question from Claude: the port's own graph code against Newton's. Anka: just divide by the object range, which exists in the model. Fact: `ModelBuilder.finalize` writes the ranges to the model (`surface_particle_start`, `surface_particle_end`, `volume_particle_start`, `volume_particle_end`). Decision: the groups are the object ranges; the union-find of the port is removed (2.5, 2.6, 2.7). Still open: particles in no object; the draft gives them one group per world, the alternative is an error at construction (question 2 of 2.8). Not decided: whether the neighbour pairs come from Newton's `construct_particle_graph` in place of the port's `element_edges` (same pairs on a test scene).
- 2026-12-02, Anka, chat, round 4, last point. Question: particles in no deformable object of Newton, one group per world or an error at construction. Decision: one group per world. Such a scene still runs (R5). Closes question 2 of 2.8 and the fork "Group of a particle" (2.7).
- 2026-12-02, Anka, chat. Word to merge the design and to start the implementation and the tests. Applied before the merge: the term "gravity share" of Claude is replaced by her term "adaptive scale" (`_particle_adaptive_scale`, `_body_adaptive_scale`, `update_particle_adaptive_scale`, `update_body_adaptive_scale`; 1.6, chapter 3). The implementation takes the draft's answer for each question that is still open (2.8 question 1; 3.8 questions 1 to 3) and names it in its report.
