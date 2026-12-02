# NeIO in newton-neural design

- Purpose: move the Neural Intrinsic Optimizer (NeIO) solver into newton-neural. One chapter per component, written before the code.
- Inputs: newton-neural at `06da4d2` (paths `newton_neural/...`), Newton at `v1.8.0`, commit `425db81f0` (paths `newton/_src/...`), the NeIO port at `2aff9356f` of branch `ankac/neio-port-impl` (package `experiments/neio`, paths `neio/...`), and `decisions.md` in this folder.
- Pseudo code convention: structured statements with real function names. Names that exist today are written as they are; names that do not exist yet carry (new) the first time. Comments stand on their own line or after #.
- Chapters: 1 the solver and its step, 2 the optimizers and their weights, 3 the adaptive start and the terms for Newton 1.8.
- Status: drafted 2026-12-01; review rounds 1 to 4 applied (2026-12-01, 2026-12-02); merged 2026-12-02. The implementation follows on branch `ankac/neio-impl`.

## 1. `SolverNeIO`: constructor and step

### 1.1 Intent

The chapter mirrors two hosts. The first is `SolverVBD` of Newton 1.8.0. Its constructor is keyword-only (`newton/_src/solvers/vbd/solver_vbd.py:439-498`). Its `step` detects collisions, sets the inertial target and the start of the iterate, runs `iterations` times `_solve_rigid_body_iteration` and `_solve_particle_iteration`, exports contact forces when asked, and writes the velocities (`solver_vbd.py:2898-3049`).

The second host is `SolverNeRD` of newton-neural (`newton_neural/_src/solvers/solver_nerd.py:35`). It has the speed options `precision`, `use_cuda_graph`, `compile` (`solver_nerd.py:117-119`). With `use_cuda_graph` it records its own step into CUDA graphs and replays them (`newton_neural/_src/core/graph.py:24-102`). Private access to another solver sits in one module that raises an error with the installed version when a name is missing (`newton_neural/_src/solvers/mujoco_staged_step.py:6`, `mujoco_staged_step.py:79-83`).

`SolverNeIO` derives from `SolverVBD` and keeps its step. It replaces the two iteration methods, as the port does (`neio/solver.py:321-352`, `neio/solver.py:387-407`): one force pass gives minus the gradient of the objective at the iterate, each optimizer turns its gradient into an update with its network, and the solver applies the update. The constructor offers the `SolverVBD` keywords of the parts NeIO has, with the same names and order, and the speed options `precision` and `compile`. It does not record graphs itself: the caller captures the step, as for every Newton solver, and the solver keeps the step capturable. All imports from `newton._src` and all private access to `SolverVBD` sit in one module with the version error.

### 1.2 Old and new

| | Today (port) | New |
|---|---|---|
| Home | Package `experiments/neio` in a Newton fork (`neio/solver.py:36`) | newton-neural: `newton_neural/_src/neio/` (network, optimizers, kernels, private access), `newton_neural/_src/solvers/solver_neio.py`, public module `newton_neural/neio.py` |
| Newton | 1.7.0.dev0 | 1.8.0 |
| Constructor | 22 keywords (`neio/solver.py:76-101`) | 1.3: names and order of `SolverVBD`; only supported keywords |
| Optimizer selection | Name string plus options dictionary | An optimizer object or `None` (chapter 2) |
| Contact option | `contact_law` | `contact_penalty` |
| Speed | `inference` option per optimizer, IEEE float32, the caller captures the step | `precision` (default `tf32`), `compile`; the caller captures the step, as in Newton |
| `step` | `step(state_in, state_out, control, contacts, dt)` (`neio/solver.py:218-221`) | Adds `observables`, as Newton 1.8.0 |
| Private Newton names | 18 imports at the top of the kernel module (`neio/kernels.py:15-36`) | One module holds them and every private access to `SolverVBD` |
| Devices | Tests skip without CUDA | CPU and CUDA; unit tests per device, example tests on CUDA as the host (`newton_neural/tests/test_examples.py:78`) |

### 1.3 Argument list

```
SolverNeIO(
    model: newton.Model,                                     # the model to step; it must be coloured (ModelBuilder.color), as for SolverVBD
    *,                                                       # keyword only, as SolverVBD
    iterations: int = 10,                                    # NeIO iterations per step; each is one force pass and one network pass
    friction_epsilon: float = 1.0e-2,                        # [m/s] slip speed below which friction is smoothed, for every contact kind
    dat_conservative_bound_relaxation: float = 0.85,         # in (0, 1); scales the bound that Divide and Truncate puts on a displacement
    integrate_with_external_rigid_solver: bool = False,      # True: another solver moves the bodies, NeIO moves the particles only
    initialization: str = "inertia-adaptive",                # where the iterate starts in a step (chapter 3):
                                                             #   "inertia-adaptive":      x + dt v + dt^2 s g; the adaptive scale s in [0, 1] is the part of gravity the node followed in the last step
                                                             #   "inertia-full":          x + dt v + dt^2 (g + f / m), the inertial target, as SolverVBD
                                                             #   "inertia-velocity-only": x + dt v, the start the networks trained with
    contact_penalty: str = "cubic",                          # normal load N of a contact with penetration p, stiffness k and band r:
                                                             #   "cubic":     N = k p^2 / r, the law the networks trained with
                                                             #   "quadratic": N = k p, the penalty of Newton's solvers
    particle_optimizer: NeIODeformable | None = None,        # optimizer of the particles (chapter 2); None = NeIODeformable() with the weights of the package
    particle_enable_self_contact: bool = False,              # detect and resolve contact between the triangles and edges of the particles
    particle_self_contact_margin: float | None = None,       # [m] distance at which a self-contact pair starts to interact; band r of that contact; None = SolverVBD default
    particle_self_contact_gap: float | None = None,          # [m] extra distance for detection only; detection queries margin + gap; None = 0
    particle_vertex_contact_buffer_size: int = 32,           # vertex-triangle pairs kept per vertex; more pairs are dropped
    particle_edge_contact_buffer_size: int = 64,             # edge-edge pairs kept per edge; more pairs are dropped
    particle_edge_parallel_epsilon: float = 1.0e-5,          # below this value two edges count as parallel in edge-edge contact
    particle_topological_contact_filter_threshold: int = 2,  # self-contact pairs closer than this number of mesh rings are ignored
    particle_rest_shape_contact_exclusion_radius: float = 0.0,   # [m] self-contact pairs closer than this in the rest shape are ignored
    particle_external_vertex_contact_filtering_map: dict | None = None,   # vertex index -> triangles that never touch it
    particle_external_edge_contact_filtering_map: dict | None = None,     # edge index -> edges that never touch it
    rigid_optimizer: NeIORigid | None = None,                # optimizer of the bodies (chapter 2); None = NeIORigid() with the weights of the package
    rigid_contact_band: float = 5.0e-3,                      # [m] band r of body-body contact: the length scale of the cubic law; the margins of the scene stay as authored
    rigid_joint_linear_ke: float | None = None,              # [N/m] penalty stiffness of the position constraints of joints; None = scene value on the model, else 1e5
    rigid_joint_angular_ke: float | None = None,             # [N m/rad] the same for the rotation constraints of joints
    rigid_joint_linear_kd: float | None = None,              # [N s/m] damping of the position constraints of joints; None = scene value on the model, else 0
    rigid_joint_angular_kd: float | None = None,             # [N m s/rad] the same for the rotation constraints of joints
    rigid_soft_enable_dat: bool = False,                     # truncate the updates of bodies and particles so that a body does not pass through cloth
    collision_pipeline: newton.CollisionPipeline | None = None,   # given: the solver runs collision detection itself and step takes contacts = None
    collision_frequency: Mapping | None = None,              # per contact kind: detect again every n iterations
    collision_frequency_type: Mapping | None = None,         # per contact kind: at which point of the step detection runs
    precision: Precision | str | None = None,                # number format of the network products: "fp32", "tf32", "fp16", "bf16"; None = "tf32", which is "fp32" on the CPU
    compile: bool | None = None,                             # torch.compile for the networks; None = True on CUDA, False on the CPU
)
```

Order and names follow `SolverVBD` (`solver_vbd.py:439-498`). `initialization`, `contact_penalty`, the two optimizers and `rigid_contact_band` have no counterpart there; each sits at the head or the end of the group it belongs to. The two speed options follow the names of `SolverNeRD`. Three deviations. `SolverNeRD` also has `use_cuda_graph` and records its own step; `SolverNeIO` has no such option, because in Newton the caller captures and the solver only keeps its step capturable (Anka, 2026-12-01, chat). `iterations` is a plain 10; `SolverVBD` has `None` there and reads the scene value (Anka, 2026-12-01, pull request). `SolverNeRD` reads the default precision from its model; `SolverNeIO` uses `"tf32"`, because one value governs two networks, and `"tf32"` becomes `"fp32"` on the CPU as in the host (`newton_neural/_src/models/stepper.py:63-64`).

Resolution order of the four joint values: the argument, then the scene value on the model (`solver_vbd.py:801-817`), then the default.

An optimizer object that is built without `checkpoint`, for example `NeIORigid(scale_by="world")`, also uses the weights of the package. A side that the model does not have builds no optimizer and loads no weights.

Not arguments: the twenty `SolverVBD` keywords of the multiplier method, the penalty ramp, the tile solve, the log-barrier law, tendons, and the three deprecated ones, because NeIO has none of these parts; `checkpoint`, `scale_by` and `history_at_step_start`, which belong to the optimizer objects (chapter 2); `articulation` of `SolverNeRD`, because NeIO steps the whole model. To verify by test before they are offered: `rigid_body_contact_buffer_size`, `rigid_body_particle_contact_buffer_size`, `rigid_soft_dat_use_interval_arithmetic`, `deterministic`, `enable_fast_math`.

### 1.4 Input types

No new input type in this chapter. The two optimizer arguments take the objects of chapter 2.

### 1.5 Data structures

The step data that the solver hands to the optimizers, `NeIOStateData` (`neio/optimizer.py:17-36`). Every member is a view of solver or `State` memory, float32. A member is `None` when the model has no entity of that kind.

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `dt` | `float` | Step size [s]. |
| `particle_q_prev`, `body_q_prev` | `[P, 3]`, `[B, 7]` | Positions [m] and poses at the step start. |
| `particle_inertia`, `body_inertia_q` | `[P, 3]`, `[B, 7]` | Inertial target of the objective. |
| `particle_q`, `body_q` | `[P, 3]`, `[B, 7]` | The iterate. It changes in place in every iteration. A pose is the position of the body origin and a quaternion (x, y, z, w). |
| `particle_forces` | `[P, 3]` | Minus the gradient of the objective at the iterate [N]; zero on kinematic particles. |
| `body_forces`, `body_torques` | `[B, 3]`, `[B, 3]` | The same for bodies, world frame; the torque is about the centre of mass [N m]. |
| `contacts` | `newton.Contacts` or `None` | The contacts of the step. The two optimizers of chapter 2 do not read them. |

`P` and `B` are the counts of particles and bodies. The force arrays are the arrays of `SolverVBD`; `_evaluate_forces` fills them once per iteration (`neio/solver.py:426`).

### 1.6 Pseudo code

```
step(state_in, state_out, control, contacts, dt, *, observables = None):       # neio/solver.py:218; new: observables; the body is SolverVBD.step, solver_vbd.py:2898, inherited
    _pre_initialization_detection(state_in, dt)                                # collision detection, when the solver owns the pipeline
    _initialize_rigid_bodies(state_in, control, contacts, dt)                  # body_inertia_q = inertial target; body_q = start of the iterate (chapter 3)
    _initialize_particles(state_in, state_out, contacts, dt)                   # inertia = inertial target; particle_q = start of the iterate (chapter 3)
    for k in range(iterations):
        _mid_step_detection(state_in, state_out, contacts, dt)                 # detection again, when collision_frequency asks for it at k
        _solve_rigid_body_iteration(state_in, state_out, control, contacts, dt)
        _solve_particle_iteration(state_in, state_out, contacts, dt)
    if observables asks for contact_f:
        _export_contact_forces(state_in, state_out, contacts, dt, observables.contact_f)   # chapter 3
    _finalize_rigid_bodies(state_in, state_out, dt)                            # adaptive scale (chapter 3); body_qd from the pose change; state_out.body_q
    _finalize_particles(state_out, dt)                                         # particle_qd = (particle_q - particle_q_prev) / dt

_solve_rigid_body_iteration(state_in, state_out, control, contacts, dt):       # neio/solver.py:321; force pass, both network passes, body update
    if k == 0:
        _begin_iterations(state_in, contacts, dt)                              # data = views of 1.5; optimizer.initialize(data)
    _evaluate_forces(state_in, state_out, control, contacts, dt)
    body_update = rigid_optimizer.iterate(data, clear_history = (k == 0))      # [B, 6]: translation of the centre of mass [m], rotation vector [rad]; chapter 2
    displacement = particle_optimizer.iterate(data, clear_history = (k == 0))  # [P, 3] [m]; it reads the same iterate and forces as the rigid pass
    for each row of body_update and of displacement:
        if the row is not finite or its node is kinematic:
            row = 0
    body_q = apply_body_update(body_q, body_update)
    if rigid_soft_enable_dat:
        _rigid_penetration_free_truncation(state_in, contacts)                 # shortens the pose change of a body that would pass a particle
        body_update = body_pose_change(body_q before the update, body_q) for each truncated body
    rigid_optimizer.commit(body_update)                                        # the history stores the update that was applied

_solve_particle_iteration(state_in, state_out, contacts, dt):                  # neio/solver.py:387
    particle_displacements += displacement
    _penetration_free_truncation(state_in, contacts)                           # particle_q = position at the step start + truncated displacement
    particle_optimizer.commit(particle_q - particle_q before this iteration)
    state_out.particle_q = state_in.particle_q

_evaluate_forces(state_in, state_out, control, contacts, dt):                  # neio/solver.py:426; one launch per element kind, atomic adds
    particle_forces = evaluate_particle_inertia_force(particle_q, inertia)     # pull to the inertial target
    for kind in triangles, bending edges, tetrahedra, springs that the model has:
        particle_forces += accumulate force of kind(particle_q, particle_q_prev)   # elastic force and its damping
    body_forces, body_torques = evaluate_body_inertia_force(body_q, body_inertia_q)
    if model.joint_count > 0:
        body_forces, body_torques += accumulate_joint_force(body_q, body_q_prev)   # plain penalty with the stiffness and damping of 1.3
    if model.attachment_particle_body_count > 0:
        accumulate_attachment_force(particle_q, body_q)                        # (new) chapter 3
    _evaluate_contact_forces(state_in, state_out, contacts, dt)                # body-particle, self-contact, body-body; load from contact_penalty
    force = 0 for each kinematic particle and body
```

Capture: the solver records no graph. The caller captures `step` with `wp.ScopedCapture`, as for every Newton solver, after one step outside the capture, because the first step compiles and allocates. From the second call on the step reads nothing back to the host and allocates nothing. Torch runs on Warp's stream, and inside a capture its temporaries come from a private memory pool, so that no other torch code reuses memory that the graph replays on. The host has this as the record path of `GraphedWork` (`graph.py:104-125`); NeIO uses it with the graph cache of the helper turned off. A capture on the CPU raises an error, as in the host, because it would record the Warp launches only.

A side without an optimizer skips its lines. The steps of `SolverVBD.step` for tendons are not listed: a model with tendons raises an error at construction. `SolverVBD.step` also updates the multipliers of the attachments after each iteration (`solver_vbd.py:3004-3020`); NeIO does not read them.

Names that exist today: `step` (`neio/solver.py:218-221`), `SolverVBD.step` (`solver_vbd.py:2898-3049`), `_solve_rigid_body_iteration` (`neio/solver.py:321-352`), `_begin_iterations` (`neio/solver.py:302-319`), `_evaluate_forces` (`neio/solver.py:426`), `apply_body_update` (`neio/kernels.py:349`), `body_pose_change` (`neio/kernels.py:374`), `_rigid_penetration_free_truncation` (`solver_vbd.py:3519`), `_solve_particle_iteration` (`neio/solver.py:387-407`), `_penetration_free_truncation` (`solver_vbd.py:3605`), `evaluate_particle_inertia_force` (`neio/kernels.py:45`), `evaluate_body_inertia_force` (`neio/kernels.py:183`), `accumulate_joint_force` (`neio/kernels.py:219`), `_evaluate_contact_forces` (`neio/solver.py:580`), the load of the contact (`neio/kernels.py:458-472`). New name: `accumulate_attachment_force`.

### 1.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| Base class | closed (Anka, 2026-12-01, chat) | `SolverNeIO` derives from `SolverVBD`. Not chosen: a solver on `SolverBase` that imports the functions and kernels. | none |
| `iterations` default | closed (Anka, 2026-12-01, pull request) | A plain 10. Not chosen: `None` with the scene value, as `SolverVBD`. | none |
| Precision | closed (Anka, 2026-12-01, chat) | Default `tf32`, as `SolverNeRD`. NeIO ran IEEE float32 until now. | Rerun of the demo scenes, `fp32` against `tf32` |
| Imports from `newton._src` | closed (Anka, 2026-12-01, chat) | Import, in one module with a version error. Not chosen: a copy of about 2,900 lines; a request to Newton to export the names. | none |
| Who captures the step | closed (Anka, 2026-12-01, chat) | The caller, as in Newton. The solver keeps the step capturable after its first call. Not chosen: `use_cuda_graph` with a graph cache in the solver, as `SolverNeRD`. | none |

### 1.8 Open questions for the reviewer

None. Closed in review round 3 (2026-12-01): the question on `dt` and the recorded graph is gone, because the solver records no graph.

## 2. The optimizers and their weights

### 2.1 Intent

The chapter mirrors how newton-neural keeps a model. A model object is built first and given to the solver, as an object or as a path (`solver_nerd.py:111-120`). Weights are one file from `checkpoint.write` with a JSON manifest (`newton_neural/_src/core/checkpoint.py:27-51`); `checkpoint.read` loads with `weights_only=True` (`checkpoint.py:54-78`). The class named in the manifest is found through a registry (`newton_neural/_src/models/nerd.py:216-258`, `newton_neural/_src/core/registry.py:12-49`). The stepper applies the precision, compiles, and checks the first step against eager IEEE float32 (`stepper.py:21`, `stepper.py:144-170`).

The NeIO optimizers do the same. `NeIORigid` and `NeIODeformable` are objects that the user can build and pass. Each loads a file in the newton-neural checkpoint format; without a path it loads the file that comes with the package. The iteration itself is the port's (`neio/rigid.py:132-153`, `neio/deformable.py:144-162`): gradient in a local frame, normalised per group, with the history of the last iterations as inputs; the network returns a direction per node and a step scale per group. The network call runs under `precision` and `compile` of the solver, and its first call is checked against eager IEEE float32 with the tolerances of the host.

### 2.2 Old and new

| | Today (port) | New |
|---|---|---|
| Base class | `NeIOOptimizer` (`neio/optimizer.py:38`) | `NeuralIntrinsicOptimizer`, spelled out |
| Construction | By the solver, `cls(solver, **options)`, from a registry of names (`neio/optimizer.py:63-68`, `neio/learned.py:44-52`) | By the user or by the solver, with no solver argument; the solver calls `bind` (`neio/optimizer.py:90-92`) |
| Group option | `group_by` (`neio/rigid.py:97`, `neio/deformable.py:89`) | `scale_by` |
| Group of a particle | Value `"deformable"`: one connected piece of particles, found by union-find over the triangle, tet and spring edges (`neio/deformable.py:65-110`) | Value `"object"`: one deformable object of Newton, a cloth or a volume with its particle range (`model.py:1699-1702`, `model.py:1720-1723`). Newton records one object per `add_cloth_*` and `add_soft_*` call (`builder.py:4532-4563`). An object can have several unconnected parts. |
| History at step start | `carry` (default) (`neio/learned.py:18`) | `clear` (default). The option is temporary: it goes away after the ablation, and the chosen behaviour stays. |
| Inference | `inference` = `compiled`, `torch`, `warp` | `precision` and `compile` of the solver. The Warp path follows after the first pull request. |
| Weights | Training files `{config, network, ...}`, path required (`neio/network.py:255-294`) | newton-neural checkpoint format; two files inside the package are the default |
| History window, two step scales | Read from the network config (`neio/network.py:235-240`) | Read from `settings` of the manifest |

### 2.3 Argument list

```
NeIORigid(
    *,
    checkpoint: str | os.PathLike | None = None,     # file in the newton-neural checkpoint format; None = the rigid file of the package
    scale_by: str = "articulation",                  # the bodies that share one gradient RMS and one step scale:
                                                     #   "articulation": the bodies of one articulation; a free body is its own group
                                                     #   "world":        all bodies of one world
    history_at_step_start: str = "clear",            # what the first iteration of a step sees of the last step (temporary option):
                                                     #   "clear":      no history, the step scale starts at its initial value
                                                     #   "carry":      the history and the step scale of the last step
                                                     #   "keep_scale": no history, but the step scale of the last step
)

NeIODeformable(
    *,
    checkpoint: str | os.PathLike | None = None,     # None = the deformable file of the package
    scale_by: str = "object",                        # the particles that share one gradient RMS and one step scale:
                                                     #   "object": the particles of one deformable object of Newton, which is one cloth or one volume
                                                     #             as one add_cloth_* or add_soft_* call adds it; it can have several unconnected parts
                                                     #   "world":  all particles of one world
    history_at_step_start: str = "clear",            # as NeIORigid
)

NeuralIntrinsicOptimizer                             # base class; a user derives from it to pass an own optimizer
    bind(solver)                                     # attach to the solver and build the caches that depend on its model; called by SolverNeIO
    initialize(data)                                 # a new step starts
    iterate(data, clear_history) -> update           # [B, 6] for bodies, [P, 3] for particles, SI, world frame
    commit(applied)                                  # the update the solver applied: zero rows where it was not finite, shortened where it was truncated
    reset(world_mask)                                # clear the history of the selected worlds
```

Any argument can be left out. `NeIORigid(scale_by="world")` uses the rigid file of the package. The five methods exist today (`neio/optimizer.py:75-92`). `repr` names the loaded file and its training step.

Not arguments: `precision`, `compile`, which are solver arguments; `inference`, which is gone.

### 2.4 Input types

| Member | Type | `SolverNeRD` counterpart | Meaning |
|---|---|---|---|
| `checkpoint` | `str`, `os.PathLike` or `None` | `nerd` given as a path (`solver_nerd.py:114`) | Where the weights come from. |
| `scale_by` | `str` | none | The normalisation group of 2.3. |
| `history_at_step_start` | `str` | none; the stepper owns the history (`stepper.py:66-68`) | Temporary option of 2.3. |
| `network` | `NeIONetwork` (attribute) | the backbone of the model | Loaded from the file, parameters frozen (`neio/network.py:120`). |

Constructor checks, in order: the values of `scale_by` and `history_at_step_start`; `checkpoint.read`; the `model` field of the manifest names this class; every network setting is in the closed list the code supports, as today (`neio/network.py:245-252`).

### 2.5 Data structures

State of one optimizer, built by `bind` (`neio/learned.py:75-119`). `N` is the number of nodes (bodies or particles), `G` the number of groups, `V` the size of a node vector (6 for a body, 3 for a particle), `S` the number of step scales per group (6 rigid, 1 deformable), `H` the history window of the network.

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `graph` | index arrays | Neighbour pairs (joints for bodies, element edges for particles), the group of each node, which nodes are free. |
| `last_gradient`, `last_update` | `float32`, `[N, V]` | Gradient and applied update of the last iteration, local frame. |
| `older` | `float32`, `[N, 2 V (H - 1)]` | The pairs before the last pair, newest first; only for `H` > 1. |
| `log_scale` | `float32`, `[G, S]` | Logarithm of the step scale of each group. |
| `initial_log_scale` | `float32`, `[G, S]` | Start value of `log_scale`, from the network setting `initial_scale`. |
| `lever` | `float32`, `[B, 1]` | `NeIORigid` only: length [m] that turns a torque into a force and an arc into an angle (`neio/rigid.py:60-90`). |
| `frames` | `float32`, `[P, 3, 3]` | `NeIODeformable` only: local frame of each particle, fitted to its neighbours in every iteration (`neio/deformable.py:130-139`). |

The group of a particle with `scale_by="object"` comes from the model, not from an analysis of the mesh. Newton 1.8 records each cloth as a surface and each tet body as a volume, with a particle range (experimental attributes of `Model`):

| Attribute of `Model` | dtype, shape | Meaning |
|---|---|---|
| `surface_particle_start`, `surface_particle_end` | `int32`, `[surface_count]` | Particle range `[start, end)` of each cloth. One entry per `add_cloth_grid` or `add_cloth_mesh` call and per cloth prim of a USD import. |
| `volume_particle_start`, `volume_particle_end` | `int32`, `[volume_count]` | Particle range `[start, end)` of each tet body. One entry per `add_soft_grid` or `add_soft_mesh` call. |

Particles that no range holds have no object: `add_particle`, `add_particles`, `add_particle_grid`, and triangles, tets and springs added one by one. Those of one world form one group (Anka, 2026-12-02, chat). The union-find of the port is removed. The neighbour pairs of the network do not change: they are the element edges.

The checkpoint file, written by `checkpoint.write`:

| Field | Type | Meaning |
|---|---|---|
| `format`, `library`, `newton` | `int`, `str`, `str` | Added by `checkpoint.write` (`checkpoint.py:41`). |
| `model` | `str` | Class name, `"NeIORigid"` or `"NeIODeformable"`; the registry resolves it (`registry.py:37-49`). |
| `settings` | `dict` | Constructor arguments of `NeIONetwork`: `input_size`, `width`, `vector_size`, `scale_size`, `depth`, `initial_scale`, `history_window`, `scale_split`, `rotation_unit`, `initial_scale_unit` (`neio/network.py:120-135`). |
| `metadata` | `dict` | `source` (name of the training run), `training_step`, `initialization` (the start the training used). |
| state | tensors | `network.state_dict()`. No optimizer state of the training. |

The package holds two files, `neio_rigid.pt` and `neio_deformable.pt`, under `newton_neural/_src/neio/weights/` (new). The rigid file is a placeholder from the current training run; a retrained network replaces it later. Sizes from the parameter counts, not measured: about 1.8 MB and 0.45 MB.

### 2.6 Pseudo code

```
NeIODeformable.bind(solver):                                                   # neio/deformable.py:91; once per model; here only the group of each particle; no analysis of the mesh
    if scale_by == "world":
        group = particle_world                                                 # [P]
    else:
        for object in the surfaces of the model, then the volumes of the model:
            for particle in [particle_start, particle_end) of object:
                group[particle] = index of object
        for world in worlds:
            group = one more group, for each particle of world in no object    # particles added one by one

NeIORigid.iterate(data, clear_history):                                        # neio/rigid.py:132; returns the update [B, 6], world frame
    if clear_history:
        _apply_history_option()
    gradient = -(body_forces, body_torques / lever), rotated into the body frame   # [B, 6]
    gradient = 0 for each kinematic body
    rms = RMS of gradient over the free coordinates of each group              # [G], one value per group
    scale = exp(log_scale)                                                     # [G, 6]
    features = soft_clip(gradient / rms, last_gradient / rms, last_update / scale, older pairs divided the same way)   # [B, 6 + 12 H]
    direction, new_log_scale = NeIONetwork.forward(features, graph, log_scale)
    step = exp(new_log_scale) * direction                                      # body frame; kept for commit
    return step rotated into the world frame, with its rotation part divided by lever

NeIODeformable.iterate(data, clear_history):                                   # neio/deformable.py:144; returns the update [P, 3]
    same steps with frames = fit_frames(particle_q) in place of the body frame; features = F^T of (gradient / rms, last_gradient / rms, last_update / scale), [P, 9]; one step scale per group

NeIONetwork.forward(features, graph, log_scale):                               # neio/network.py:183
    hidden = input_encoder(features)                                           # per node: linear, SiLU, linear
    for block in blocks:
        hidden += projection(mean over the neighbours of norm1(hidden))        # the only exchange between nodes
        hidden += mlp(norm2(hidden))
    hidden = output_norm(hidden)
    direction = tanh(direction_head(hidden))                                   # [N, V], each component in (-1, 1)
    pooled = mean of hidden over the nodes of each group                       # [G, width]
    new_log_scale = log_scale + 2 * tanh(scale_head(pooled) / 2) - 1           # [G, S]
    return direction, new_log_scale

commit(applied):                                                               # neio/rigid.py:155, neio/deformable.py:164; then _store_history, neio/learned.py:149
    for group in groups:
        if a gradient, an update or the new step scale of the group is not finite:
            last_gradient = 0; last_update = 0; older = 0
            log_scale = initial_log_scale                                      # the group starts again
        else:
            older = (last_gradient, last_update) in front, oldest pair dropped
            last_gradient = gradient; last_update = applied
            log_scale = new_log_scale

_apply_history_option():                                                       # neio/learned.py:121; at the first iteration of a step
    if history_at_step_start == "carry":
        return
    last_gradient = 0; last_update = 0; older = 0
    if history_at_step_start == "clear":
        log_scale = initial_log_scale
```

All names exist today: `NeIODeformable.bind` (`neio/deformable.py:91-110`), the object ranges of `Model` (Newton 1.8, `model.py:1699-1702`, `model.py:1720-1723`), `NeIORigid.iterate` (`neio/rigid.py:132-153`), `NeIODeformable.iterate` (`neio/deformable.py:144-162`), `fit_frames` (`neio/deformable.py:130-139`), `soft_clip` and the features (`neio/network.py:24-44`), the group RMS (`neio/network.py:59`), `NeIONetwork.forward` (`neio/network.py:175-201`), `commit` (`neio/rigid.py:155-167`, `neio/deformable.py:164-168`), `_store_history` (`neio/learned.py:149-168`), `_apply_history_option` (`neio/learned.py:121-132`). For a rigid network with `rotation_unit` `"radian"` the lever is 1.

### 2.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| Optimizer selection | closed (Anka, 2026-12-01, chat) | Objects only; `None` and a missing `checkpoint` both mean the weights of the package. | none |
| Name of the group option | closed (Anka, 2026-12-01, pull request) | `scale_by`. | none |
| Group of a particle | closed (Anka, 2026-12-02, pull request and chat) | `"object"`: the deformable object of Newton, not a connected piece. The groups are the object ranges of the model; the union-find is removed (Anka, 2026-12-02, chat). Particles in no object: one group per world. Not chosen: an error at construction. | none |
| History at step start | `history_at_step_start`, temporary (Anka, 2026-12-01, chat and pull request) | Default `clear`. The option is removed after the ablation. | Rerun of the demo scenes, `clear` against `carry` |
| Where the weights live | closed (Anka, 2026-12-01, chat) | Inside the package, one rigid file and one deformable file. | none |
| Training files | none | The retrained network arrives in the training format. A conversion function in the package (this draft); a script outside the package; the optimizer reads both formats. | none |
| Class names | none | `NeuralIntrinsicOptimizer`, `NeIORigid`, `NeIODeformable`, `NeIONetwork` (this draft); the kind first, as `SolverNeRD` and `BackboneMLP`. The maintainers decide. | none |

### 2.8 Open questions for the reviewer

1. Where does the conversion from the training format live? (fork "Training files")
2. Closed (Anka, 2026-12-02, chat): particles in no deformable object of Newton form one group per world.

## 3. The adaptive start and the terms for Newton 1.8

### 3.1 Intent

`SolverVBD` of Newton 1.8.0 starts every node at the full inertial target (`newton/_src/solvers/vbd/particle_vbd_kernels.py:1414-1441`). The port adds the start `x + dt v` (`neio/solver.py:241-300`). The VBD paper has a third start, option (d): `x = x_t + h v_t + h^2 a~`, where `a~` is the external acceleration times the adaptive scale `s`, the part of it that the node followed in the last step. Newton 1.8.0 also adds two things to the step of `SolverVBD`: attachments between a particle and a body point (`solver_vbd.py:2732-2769`), and the export of one wrench per contact record (`solver_vbd.py:5083-5098`).

This chapter gives NeIO all three. The adaptive start becomes the default. The adaptive scale is computed as the last action of a step, when the velocity at the step start and the new velocity both exist; the next step only reads it. An attachment is a penalty term in the force pass. The contact wrenches come from NeIO's own contact load at the final iterate.

### 3.2 Old and new

| | Today (port) | New |
|---|---|---|
| Start of the iterate | `inertia-full` (default) or `inertia-velocity-only` (`neio/solver.py:241-300`) | Default `inertia-adaptive` |
| History for the start | none | One number per node, the adaptive scale `s`; no velocity of an earlier step is kept |
| Particle-body attachments | Not in Newton 1.7 | A penalty term in `_evaluate_forces` |
| Contact force observable | Not in Newton 1.7 | `_export_contact_forces` is replaced |
| Tendons | Not in Newton 1.7 | A model with tendons raises an error at construction; a later pull request adds them |

### 3.3 Argument list

No new argument. The start is selected by `initialization` of 1.3. The new kernels:

```
set_adaptive_particle_start(dt, particle_qd, scale, gravity) -> particle_displacements          # one thread per particle
set_adaptive_body_start(dt, body_q_start, body_qd_start, scale, gravity) -> body_q               # one thread per body
update_particle_adaptive_scale(dt, particle_q_prev, particle_q, particle_qd, gravity) -> scale    # one thread per particle
update_body_adaptive_scale(dt, body_q_prev, body_q, body_qd_start, gravity) -> scale              # one thread per body
accumulate_attachment_force(dt, particle_q, body_q, particle_q_prev, body_q_prev, rho) -> forces # one thread per attachment
```

### 3.4 Input types

No new input type. The attachments are the model arrays of Newton 1.8.0 (`newton/_src/sim/model.py:1282-1293`): body, particle, body point [m], stiffness [N/m] or infinity for a hard attachment, damping [N s/m], enabled.

### 3.5 Data structures

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `_particle_adaptive_scale` (new) | `float`, `[P]` | Adaptive scale `s` in [0, 1]: the part of gravity that the particle followed in the last step. Written as the last action of each step, read by the start of the next step. Zero at construction and for the worlds of a `reset`. |
| `_body_adaptive_scale` (new) | `float`, `[B]` | The same for the centre of mass of a body. |
| `_body_qd_start` | `spatial_vector`, `[B]` | Exists in the port (`neio/solver.py:244-246`): the body velocity at the step start. It is saved because the start phase of `SolverVBD` overwrites `state_in.body_qd` (`solver_vbd.py:4163`). |
| `_attachment_particle_body_rho` | `float`, `[A]` | Exists in `SolverVBD`, filled once per step (`solver_vbd.py:2732-2769`). NeIO reads it as the stiffness of a hard attachment [N/m]. |
| `observables.contact_f` | `spatial_vector`, `[rigid_contact_max + soft_contact_max]` | One wrench per contact record, rigid records first, as `SolverVBD` (`solver_vbd.py:5083-5098`). |

`A` is the count of particle-body attachments. The particle velocity of `state_in` needs no copy: `SolverVBD` only reads it during the step (`solver_vbd.py:3741`) and writes the new velocity in the finalize phase (`solver_vbd.py:5360`). The adaptive scale is computed before that phase, so it is also correct when `state_in` and `state_out` are the same object.

### 3.6 Pseudo code

```
_initialize_particles(state_in, state_out, contacts, dt):                      # neio/solver.py:267
    forward_step(dt, gravity, particle_q, particle_qd, particle_f)             # particle_vbd_kernels.py:1414; inertia = full target, unchanged
    if initialization == "inertia-adaptive":
        set_adaptive_particle_start(dt, particle_qd, _particle_adaptive_scale, gravity)   # (new)
    elif initialization == "inertia-velocity-only":
        set_velocity_only_particle_start(dt, particle_qd)                      # neio/kernels.py:403; displacement = dt v
    _penetration_free_truncation(state_in, contacts)                           # solver_vbd.py:3605; particle_q = start + truncated displacement

set_adaptive_particle_start(dt, v, s, gravity):                                # (new); one thread per particle
    for p in particles:
        if p is not active or has no mass:
            particle_displacements[p] = 0
            continue
        particle_displacements[p] = dt * v[p] + dt * dt * s[p] * gravity[world of p]   # full velocity, scaled gravity

_initialize_rigid_bodies(state_in, control, contacts, dt, update_rigid_history):   # neio/solver.py:241
    same steps with set_adaptive_body_start (new) and _body_adaptive_scale: the centre of mass moves by dt v + dt dt s g; the rotation uses the full angular velocity

_finalize_rigid_bodies(state_in, state_out, dt):                               # neio/solver.py:417; SolverVBD.step calls it before _finalize_particles
    if initialization == "inertia-adaptive":
        update_particle_adaptive_scale(dt, particle_q_prev, state_in.particle_q, state_in.particle_qd, gravity)   # (new)
        update_body_adaptive_scale(dt, body_q_prev, state_in.body_q, _body_qd_start, gravity)   # (new); same rule on the centre of mass
    SolverVBD._finalize_rigid_bodies(state_in, state_out, dt)                  # solver_vbd.py:5365; writes the new velocities

update_particle_adaptive_scale(dt, x_start, x, v_start, gravity):               # (new); one thread per particle
    for p in particles:
        g = gravity[world of p]
        if |g| == 0:
            _particle_adaptive_scale[p] = 0
            continue
        v_new = (x[p] - x_start[p]) / dt                                       # the velocity that SolverVBD writes next
        a = (v_new - v_start[p]) / dt                                          # acceleration of this step
        _particle_adaptive_scale[p] = clamp(dot(a, g) / dot(g, g), 0, 1)        # 1 in free fall, 0 at rest on a support

accumulate_attachment_force(dt, particle_q, body_q, particle_q_prev, body_q_prev):   # (new); one thread per attachment; called in _evaluate_forces
    for i in attachments:
        if not enabled[i] or stiffness[i] <= 0:
            continue
        C = particle_q[particle[i]] - body_q[body[i]] * body_point[i]          # [m]
        C_prev = the same difference with particle_q_prev and body_q_prev      # at the step start
        if stiffness[i] is infinite:
            k = _attachment_particle_body_rho[i]; kd = 0                       # hard: the penalty value of SolverVBD, no multiplier
        else:
            k = stiffness[i]; kd = damping[i]
        f = -k * C - kd * (C - C_prev) / dt
        particle_forces[particle[i]] += f                                      # atomic
        body_forces[body[i]] -= f; body_torques[body[i]] -= cross(anchor - centre of mass, f)   # atomic; skipped when another solver moves the bodies

_export_contact_forces(state_in, state_out, contacts, dt, contact_f):          # overrides solver_vbd.py:5083; called before the finalize phases
    contact_f = 0
    for record in rigid contact records:
        contact_f[record] = wrench of the contact_penalty load at the final iterate   # sign and reference point as solver_vbd.py:5100
    for record in soft contact records:
        contact_f[rigid_contact_max + record] = wrench of the contact_penalty load on the body side
```

Names that exist today: `_initialize_particles` (`neio/solver.py:267-300`), `forward_step` (`particle_vbd_kernels.py:1414-1441`), `set_velocity_only_particle_start` (`neio/kernels.py:403-419`), `_penetration_free_truncation` (`solver_vbd.py:3605`), `_initialize_rigid_bodies` (`neio/solver.py:241-265`), `_finalize_rigid_bodies` (`neio/solver.py:417-423`, `solver_vbd.py:5365`), `_export_contact_forces` (`solver_vbd.py:5083-5098`). New names: `set_adaptive_particle_start`, `set_adaptive_body_start`, `update_particle_adaptive_scale`, `update_body_adaptive_scale`, `accumulate_attachment_force`, the override of `_export_contact_forces`.

The inertial target in the energy keeps the full external acceleration. The adaptive scale uses the `dt` of the step in which the acceleration happened.

### 3.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| Start of the iterate | closed (Anka, 2026-12-01, chat) | Default `inertia-adaptive`. The networks trained with `inertia-velocity-only`. | Rerun of the demo scenes, one column with the port's defaults |
| History for the adaptive start | closed (Anka, 2026-12-01, chat) | The adaptive scale `s` is computed at the end of each step and stored, one number per node. A velocity is saved only where the step overwrites `state_in` (bodies). Not chosen: velocities of the previous step in the solver; custom attributes on the `State`; the inertial target of the last step. | none |
| Hard attachment | closed (Anka, 2026-12-01, chat) | A spring with the penalty value of `SolverVBD`, no multipliers. | none |
| Tendons | closed (Anka, 2026-12-01, chat) | Error at construction now; a later pull request adds the term. | none |
| External forces in the adaptive start | none | Gravity only (this draft); gravity plus `particle_f` and `body_f`. | none yet |

### 3.8 Open questions for the reviewer

1. Adaptive start for bodies: the rule acts on the linear velocity of the centre of mass, and the rotation starts with the full angular velocity. Correct? (3.6, `set_adaptive_body_start`)
2. Adaptive start: is the external acceleration gravity only, or also `particle_f` and `body_f`? (fork "External forces in the adaptive start")
3. First step and after a reset: the adaptive scale is zero, so the start is `x + dt v`. Correct? (3.5, `_particle_adaptive_scale`)
