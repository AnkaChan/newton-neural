# NeIO in newton-neural design

- Purpose: move the Neural Intrinsic Optimizer (NeIO) solver into newton-neural. One chapter per component, written before the code.
- Inputs: newton-neural at `06da4d2` (paths `newton_neural/...`), Newton at `v1.8.0`, commit `425db81f0` (paths `newton/_src/...`), the NeIO port at `2aff9356f` of branch `ankac/neio-port-impl` (package `experiments/neio`, paths `neio/...`), and `decisions.md` in this folder (rulings M1 to M21).
- Pseudo code convention: structured statements with real function names. Names that exist today are written as they are; names that do not exist yet carry (new) the first time. Comments stand on their own line or after #.
- Status: chapter 1 drafted 2026-12-01, review round 1 applied 2026-12-01. Nothing implemented.

## 1. `SolverNeIO` and its optimizers

### 1.1 Intent

The chapter mirrors two hosts. The first is `SolverNeRD`, the solver of newton-neural (`newton_neural/_src/solvers/solver_nerd.py:35`). Its constructor takes the model object or a path and the three speed options `precision`, `use_cuda_graph`, `compile` (`solver_nerd.py:111-120`). Its `step` validates the arguments and hands the work to `GraphedWork.run` (`solver_nerd.py:212`), which runs the first call eagerly and then records and replays one CUDA graph per tuple of argument objects (`newton_neural/_src/core/graph.py:24-102`). The stepper applies the precision, compiles, and checks the first step against eager IEEE float32 (`newton_neural/_src/models/stepper.py:21`, `stepper.py:144-170`). Weights are one file from `checkpoint.write` with a JSON manifest (`newton_neural/_src/core/checkpoint.py:27-51`), and the class named in the manifest is found through a registry (`newton_neural/_src/models/nerd.py:216-258`, `newton_neural/_src/core/registry.py:12-49`). Private access to another solver sits in one module that raises an error with the installed version when a name is missing (`newton_neural/_src/solvers/mujoco_staged_step.py:6`, `mujoco_staged_step.py:79-83`).

The second host is `SolverVBD` of Newton 1.8.0. Its constructor is keyword-only (`newton/_src/solvers/vbd/solver_vbd.py:439-498`). Its `step` calls the phases as methods: initialize, the iteration loop with `_solve_rigid_body_iteration` and `_solve_particle_iteration`, the contact force export, finalize (`solver_vbd.py:2898-3049`).

`SolverNeIO` does the same. It derives from `SolverVBD` and replaces the two iteration methods with one force pass and one pass of each learned optimizer, as the port does (`neio/solver.py:321-352`, `neio/solver.py:387-407`). Its constructor offers the `SolverVBD` keywords of the parts it has, with the same names, order and defaults, and the three speed options of `SolverNeRD`. Its `step` runs through `GraphedWork`. Each optimizer is an object that loads a newton-neural checkpoint; with no object given, the solver loads the weights that come with the package. All imports from `newton._src` and all private access to `SolverVBD` sit in one module with the version error.

### 1.2 Old and new

| | Today (port) | New |
|---|---|---|
| Home | Package `experiments/neio` in a Newton fork (`neio/solver.py:36`) | newton-neural: `newton_neural/_src/neio/` (network, optimizers, kernels, private access), `newton_neural/_src/solvers/solver_neio.py`, public module `newton_neural/neio.py` |
| Newton | 1.7.0.dev0 | 1.8.0 |
| Constructor | 22 keywords, some with fixed values where `SolverVBD` reads the scene (`neio/solver.py:76-101`) | 1.3: `SolverVBD` names, order and `None` defaults; only supported keywords |
| Optimizer selection | Name string plus options dictionary; the optimizer constructor takes the solver (`neio/learned.py:44-52`, `neio/optimizer.py:70-72`) | An optimizer object or `None`; the solver attaches it with `bind` (`neio/optimizer.py:90-92`) |
| Speed | `inference` option per optimizer, IEEE float32, the caller captures the step | `precision` (default `tf32`), `compile`, `use_cuda_graph`; first-step check against eager IEEE float32 |
| Start of the iterate | `inertia-full` (default) or `inertia-velocity-only` (`neio/solver.py:241-300`) | Default `inertia-adaptive`: full velocity, gravity scaled by the acceleration of the last step |
| History at step start | `carry` (default) (`neio/learned.py:18`) | `clear` (default) |
| Particle-body attachments | Not in Newton 1.7 | A penalty term in the force pass |
| Contact force observable | Not in Newton 1.7 | `contact_f` from NeIO's own contact law at the final iterate |
| Tendons | Not in Newton 1.7 | A model with tendons raises an error at construction; a later pull request adds them |
| Weights | Training files `{config, network, ...}`, path required (`neio/network.py:255-294`) | newton-neural checkpoint format; two files inside the package are the default |
| Private Newton names | 18 imports at the top of the kernel module (`neio/kernels.py:15-36`) | One module holds them and every private access to `SolverVBD` |
| Devices | Tests skip without CUDA | CPU and CUDA; unit tests per device, example tests on CUDA as the host (`newton_neural/tests/test_examples.py:78`) |

### 1.3 Argument list

```
SolverNeIO(
    model: newton.Model,
    *,                                                             # keyword only, as SolverVBD
    iterations: int | None = None,                                 # None = newton:maxSolverIterations of the scene, else 10
    friction_epsilon: float = 1.0e-2,                              # as SolverVBD
    dat_conservative_bound_relaxation: float = 0.85,               # in (0, 1), as SolverVBD
    integrate_with_external_rigid_solver: bool = False,            # True = another solver moves the bodies
    initialization: str = "inertia-adaptive",                      # NeIO; also "inertia-full", "inertia-velocity-only"
    contact_law: str = "cubic",                                    # NeIO; also "quadratic"
    particle_optimizer: NeIODeformable | None = None,              # NeIO; None = weights of the package
    particle_enable_self_contact: bool = False,
    particle_self_contact_margin: float | None = None,             # [m]
    particle_self_contact_gap: float | None = None,                # [m]
    particle_vertex_contact_buffer_size: int = 32,
    particle_edge_contact_buffer_size: int = 64,
    particle_edge_parallel_epsilon: float = 1.0e-5,
    particle_topological_contact_filter_threshold: int = 2,        # rings
    particle_rest_shape_contact_exclusion_radius: float = 0.0,     # [m]
    particle_external_vertex_contact_filtering_map: dict | None = None,
    particle_external_edge_contact_filtering_map: dict | None = None,
    rigid_optimizer: NeIORigid | None = None,                      # NeIO; None = weights of the package
    rigid_contact_band: float = 5.0e-3,                            # NeIO; band of the contact law [m]
    rigid_joint_linear_ke: float | None = None,                    # [N/m]; None = model.vbd value, else 1e5
    rigid_joint_angular_ke: float | None = None,                   # [N m/rad]; None = model.vbd value, else 1e5
    rigid_joint_linear_kd: float | None = None,                    # [N s/m]; None = model.vbd value, else 0
    rigid_joint_angular_kd: float | None = None,                   # [N m s/rad]; None = model.vbd value, else 0
    rigid_soft_enable_dat: bool = False,
    collision_pipeline: newton.CollisionPipeline | None = None,
    collision_frequency: Mapping | None = None,
    collision_frequency_type: Mapping | None = None,
    precision: Precision | str | None = None,                      # NeIO; "fp32", "tf32", "fp16", "bf16"; None = "tf32"
    use_cuda_graph: bool = True,                                   # NeIO; replay the step from CUDA graphs
    compile: bool | None = None,                                   # NeIO; None = True on CUDA, False on the CPU
)
```

Order and names follow `SolverVBD` (`solver_vbd.py:439-498`). The keywords marked NeIO have no counterpart there; each sits at the head or the end of the group it belongs to. The three speed options follow the names and the order of `SolverNeRD` (`solver_nerd.py:117-119`). One deviation: `SolverNeRD` reads the default precision from its model, and `SolverNeIO` uses `"tf32"`, because one value governs two networks. `"tf32"` becomes `"fp32"` on the CPU, as in the host (`stepper.py:63-64`).

Resolution order: an argument, then the scene value on the model where `SolverVBD` reads one (`iterations`, the four joint values; `solver_vbd.py:801-817`), then the default.

The band: `rigid_contact_band` is the distance at which the contact law starts to act. It is a NeIO value. The margins of the shapes stay as the scene authored them, and a scene is never changed to suit NeIO.

Not arguments: the twenty `SolverVBD` keywords of the multiplier method, the penalty ramp, the tile solve, the log-barrier law, tendons, and the three deprecated ones, because NeIO has none of these parts; `checkpoint`, `group_by` and `history_at_step_start`, which belong to the optimizer objects (1.4); `articulation` of `SolverNeRD`, because NeIO steps the whole model. To verify by test before they are offered: `rigid_body_contact_buffer_size`, `rigid_body_particle_contact_buffer_size`, `rigid_soft_dat_use_interval_arithmetic`, `deterministic`, `enable_fast_math`.

### 1.4 Input types

`NeIORigid` and `NeIODeformable` derive from `NeuralIntrinsicOptimizer` (today `NeIOOptimizer`, `neio/optimizer.py:38`). Both have the same constructor.

| Member | Type | `SolverNeRD` counterpart | Meaning |
|---|---|---|---|
| `checkpoint` | `str`, `os.PathLike` or `None` | `nerd` given as a path (`solver_nerd.py:114`) | File in the newton-neural checkpoint format. `None` = the file of the package for this class. |
| `group_by` | `str` | none | The nodes that share one gradient RMS and one step scale. `NeIORigid`: `"articulation"` (default), `"world"`. `NeIODeformable`: `"deformable"` (default), `"world"`. |
| `history_at_step_start` | `str` | none; the stepper owns the history (`stepper.py:66-68`) | `"clear"` (default), `"carry"`, `"keep_scale"` (`neio/learned.py:18`). |
| `network` | `NeIONetwork` (attribute) | the backbone of the model | Loaded from the file, parameters frozen (`neio/network.py:120`). |

Constructor checks, in order: the values of `group_by` and `history_at_step_start`; `checkpoint.read` with `weights_only=True` (`checkpoint.py:54-78`); the `model` field of the manifest names this class; every network setting is in the closed list the code supports, as today (`neio/network.py:245-252`). The constructor takes no solver. `SolverNeIO` calls `bind(solver)`, which builds the caches that depend on the model. `repr` names the loaded file and its training step.

What the type adds: a user can derive an own optimizer from `NeuralIntrinsicOptimizer` and pass the object. The five hooks stay as they are: `initialize`, `iterate`, `commit`, `reset`, `bind` (`neio/optimizer.py:75-92`).

### 1.5 Data structures

New arrays of the solver, and existing ones that get a new reader:

| Attribute | dtype, shape | Meaning |
|---|---|---|
| `_particle_gravity_share` (new) | `float`, `[P]` | Share `s` in [0, 1] of gravity that the particle followed in the last step. Written as the last action of each step, read by the start of the next step. Zero at construction and for the worlds of a `reset`. |
| `_body_gravity_share` (new) | `float`, `[B]` | The same for the centre of mass of a body. |
| `_body_qd_start` | `spatial_vector`, `[B]` | Exists in the port (`neio/solver.py:244-246`): the body velocity at the step start. It is saved because the start phase of `SolverVBD` overwrites `state_in.body_qd` (`solver_vbd.py:4163`). |
| `_attachment_particle_body_rho` | `float`, `[A]` | Exists in `SolverVBD`, filled once per step (`solver_vbd.py:2732-2769`). NeIO reads it as the stiffness of a hard attachment [N/m]. |
| `observables.contact_f` | `spatial_vector`, `[rigid_contact_max + soft_contact_max]` | One wrench per contact record, rigid records first, as `SolverVBD` (`solver_vbd.py:5083-5098`). |

`P`, `B`, `A` are the counts of particles, bodies and particle-body attachments. The particle velocity of `state_in` needs no copy: `SolverVBD` only reads it during the step (`solver_vbd.py:3741`) and writes the new velocity in the finalize phase (`solver_vbd.py:5360`). The share is computed before that phase, so it is also correct when `state_in` and `state_out` are the same object. The attachment inputs are the model arrays of Newton 1.8.0: body, particle, body point [m], stiffness [N/m] or infinity, damping [N s/m], enabled (`newton/_src/sim/model.py:1282-1293`).

The checkpoint file, written by `checkpoint.write`:

| Field | Type | Meaning |
|---|---|---|
| `format`, `library`, `newton` | `int`, `str`, `str` | Added by `checkpoint.write` (`checkpoint.py:41`). |
| `model` | `str` | Class name, `"NeIORigid"` or `"NeIODeformable"`; the registry resolves it (`registry.py:37-49`). |
| `settings` | `dict` | Constructor arguments of `NeIONetwork`: `input_size`, `width`, `vector_size`, `scale_size`, `depth`, `initial_scale`, `history_window`, `scale_split`, `rotation_unit`, `initial_scale_unit` (`neio/network.py:120-135`). |
| `metadata` | `dict` | `source` (name of the training run), `training_step`, `initialization` (the start the training used). |
| state | tensors | `network.state_dict()`. No optimizer state of the training. |

The package holds two files, `neio_rigid.pt` and `neio_deformable.pt`, under `newton_neural/_src/neio/weights/` (new). The rigid file is a placeholder from the current training run; a retrained network replaces it later. Sizes from the parameter counts, not measured: about 1.8 MB and 0.45 MB.

### 1.6 Pseudo code

```
step(state_in, state_out, control, contacts, dt, *, observables = None):       # neio/solver.py:218; new: observables, GraphedWork
    _work.run(state_in, state_out, control, contacts, dt, observables)         # graph.py:56; first call eager, then record and replay

_advance(state_in, state_out, control, contacts, dt, observables):             # (new); the work of GraphedWork
    _first_iteration = True
    SolverVBD.step(state_in, state_out, control, contacts, dt, observables = observables)   # solver_vbd.py:2898; calls the methods below; torch runs on Warp's stream (torch_on_warp_stream, stream.py:25)

_initialize_particles(state_in, state_out, contacts, dt):                      # neio/solver.py:267
    forward_step(dt, gravity, particle_q, particle_qd, particle_f)             # particle_vbd_kernels.py:1414; inertia = full target, unchanged
    if initialization == "inertia-adaptive":
        set_adaptive_particle_start(dt, particle_qd, _particle_gravity_share, gravity)   # (new)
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
    same steps with set_adaptive_body_start (new) and _body_gravity_share: the centre of mass moves by dt v + dt dt s g; the rotation uses the full angular velocity

_finalize_rigid_bodies(state_in, state_out, dt):                               # neio/solver.py:417; SolverVBD.step calls it before _finalize_particles
    if initialization == "inertia-adaptive":
        update_particle_gravity_share(dt, particle_q_prev, state_in.particle_q, state_in.particle_qd, gravity)   # (new)
        update_body_gravity_share(dt, body_q_prev, state_in.body_q, _body_qd_start, gravity)   # (new); same rule on the centre of mass
    SolverVBD._finalize_rigid_bodies(state_in, state_out, dt)                  # solver_vbd.py:5365; writes the new velocities

update_particle_gravity_share(dt, x_start, x, v_start, gravity):               # (new); one thread per particle
    for p in particles:
        g = gravity[world of p]
        if |g| == 0:
            _particle_gravity_share[p] = 0
            continue
        v_new = (x[p] - x_start[p]) / dt                                       # the velocity that SolverVBD writes next
        a = (v_new - v_start[p]) / dt                                          # acceleration of this step
        _particle_gravity_share[p] = clamp(dot(a, g) / dot(g, g), 0, 1)        # 1 in free fall, 0 at rest on a support

accumulate_attachment_force(dt, particle_q, body_q, particle_q_prev, body_q_prev):   # (new); one thread per attachment; called in _evaluate_forces, neio/solver.py:426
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

_export_contact_forces(state_in, state_out, contacts, dt, contact_f):          # overrides solver_vbd.py:5083; SolverVBD.step calls it before the finalize phases
    contact_f = 0
    for record in rigid contact records:
        contact_f[record] = wrench of contact_law at the final iterate         # sign and reference point as solver_vbd.py:5100
    for record in soft contact records:
        contact_f[rigid_contact_max + record] = wrench of contact_law on the body side
```

Names that exist today: `step` (`neio/solver.py:218-221`), `GraphedWork.run` (`graph.py:56-102`), `torch_on_warp_stream` (`newton_neural/_src/core/stream.py:25`), `SolverVBD.step` (`solver_vbd.py:2898-3049`), `_initialize_particles` (`neio/solver.py:267-300`), `forward_step` (`newton/_src/solvers/vbd/particle_vbd_kernels.py:1414-1441`), `set_velocity_only_particle_start` (`neio/kernels.py:403-419`), `_penetration_free_truncation` (`solver_vbd.py:3605`), `_initialize_rigid_bodies` (`neio/solver.py:241-265`), `_finalize_rigid_bodies` (`neio/solver.py:417-423`, `solver_vbd.py:5365`), `_evaluate_forces` (`neio/solver.py:426`), `_export_contact_forces` (`solver_vbd.py:5083-5098`). New names: `_advance`, `set_adaptive_particle_start`, `set_adaptive_body_start`, `update_particle_gravity_share`, `update_body_gravity_share`, `accumulate_attachment_force`, the override of `_export_contact_forces`.

The adaptive start is option (d) of the VBD paper: `x = x_t + h v_t + h^2 a~`, with `a~` the external acceleration scaled by the share of it that the node followed in the last step. The inertial target in the energy keeps the full external acceleration. The share is computed as the last action of a step, when both velocities exist: the velocity at the step start and the new one. The next step only reads the share, so no velocity of an earlier step is kept, and the share uses the `dt` of the step in which the acceleration happened.

### 1.7 Forks

| Fork | Switch | Options | Ablation entry |
|---|---|---|---|
| Start of the iterate | closed (Anka, 2026-12-01, chat) | Default `inertia-adaptive`. The networks trained with `inertia-velocity-only`. | Rerun of the page scenes, one column with the port's defaults |
| History at step start | closed (Anka, 2026-12-01, chat) | Default `clear`. | Same rerun |
| Precision | closed (Anka, 2026-12-01, chat) | Default `tf32`, as `SolverNeRD`. NeIO ran IEEE float32 until now. | Same rerun, `fp32` against `tf32` |
| Hard attachment | closed (Anka, 2026-12-01, chat) | A spring with the penalty value of `SolverVBD`, no multipliers. | none |
| Tendons | closed (Anka, 2026-12-01, chat) | Error at construction now; a later pull request adds the term. | none |
| History for the adaptive start | closed (Anka, 2026-12-01, chat) | The share `s` is computed at the end of each step and stored, one number per node. A velocity is saved only where the step overwrites `state_in` (bodies). Not chosen: velocities of the previous step in the solver; custom attributes on the `State`; the inertial target of the last step. | none |
| External forces in the adaptive start | none | Gravity only (this draft); gravity plus `particle_f` and `body_f`. | none yet |
| `dt` and the recorded graph | none | `GraphedWork` keys a graph on argument objects, and `dt` is a number. One `GraphedWork` per `dt` value (this draft, no change to the host); a key argument in `GraphedWork.run` (small change to the host). | none, implementation detail |
| Training files | none | The retrained network arrives in the training format. A conversion function in the package (this draft); a script outside the package; the optimizer reads both formats. | none |
| Class names | none | `NeuralIntrinsicOptimizer`, `NeIORigid`, `NeIODeformable`, `NeIONetwork` (this draft); the kind first, as `SolverNeRD` and `BackboneMLP`. The maintainers decide. | none |

### 1.8 Open questions for the reviewer

1. Adaptive start for bodies: the rule acts on the linear velocity of the centre of mass, and the rotation starts with the full angular velocity. Correct? (1.6, `set_adaptive_body_start`)
2. Adaptive start: is the external acceleration gravity only, or also `particle_f` and `body_f`? (fork "External forces in the adaptive start")
3. First step and after a reset: the share is zero, so the start is `x + dt v`. Correct? (1.5, `_particle_gravity_share`)
4. `dt`: one set of graphs per `dt` value, or a key argument in `GraphedWork.run`? (fork "`dt` and the recorded graph")
5. Where does the conversion from the training format live? (fork "Training files")
