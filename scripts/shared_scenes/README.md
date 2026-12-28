# Shared manipulation scenes · December 28

[HARP extension](harp/README.md) adds a separate local collection for the Rizon4s and Sharpa Hand. It keeps both solver inputs aligned and leaves the FR3 release below unchanged.
[Review all 372 attempts](https://ankachen.com/artifacts/nedo-shared-scenes-20261228/index.html#handover/0) or [download the per-attempt table](https://ankachen.com/artifacts/nedo-shared-scenes-20261228/trials.csv).

This release tests data reuse for two rigid solvers. It covers one robot family, one workbench, 12 task layouts and 31 attempts per layout. It contains reference trajectories and aligned training inputs. No solver has been trained on this release. Neither solver has a task success score here.

## Run one attempt

Start in this directory. Set the runtime paths in the [training data guide](../../nedo_training/rigid_data/README.md). The script looks for release next to the repository unless you set SCENE_BANK.

```bash
./run.sh list
./run.sh replay handover 27
./run.sh run handover 27
./run.sh rebuild handover 27
./run.sh play load 0
./run.sh verify
./run.sh reduced handover
./run.sh maximal handover
```

- `replay` initializes once, plays the saved controls through native mj_step and compares the state, warm start and acceleration at every step. Exact equality is specific to the collection environment.
- `run` recomputes IK and controls with the compiled model in a temporary directory. `rebuild` also imports the original URDF. Both compare all arrays. `play` needs a display and shows native collision geometry. The website has separate visual and collision modes.
- `verify` checks release hashes, seed membership, phase coverage, distinct steps and alignment to raw trajectories. `reduced` and `maximal` require CUDA. Omit the scene name to check all 12.
- `WORKERS=12 ./run.sh generate /new/path` creates a new bank. The script refuses to overwrite an existing directory. Set `SCENE_BANK` for subsequent commands. `./run.sh gallery /new/site /path/to/three/package` needs a Three.js package with build/three.min.js and LICENSE. Serve over HTTP so the browser can fetch binary files.
- Set `SCENE_PYTHON`, `FR3_ASSET` and `MAXIMAL_RUNTIME` on another machine. They point to a Python executable, the franka_emika_panda asset folder and the directory containing the pinned leco package. The tested maximal training runtime is the rigid-history-1227 snapshot, base 1b8aa5fda6372af135c933816aab3ed80200c500. Set REDUCED_ROOT to the external AlphaNIST checkout. The training branch checks use 0ec9927. The tested environment used Python 3.12, Newton 1.9.0.dev0, MuJoCo 4.0.2, MuJoCo Warp 4.0.1, Warp 1.17.0, SciPy 1.17.0, NumPy 2.5.1 and Torch 2.11.0+cu130.

For the portable review download, extract the archive and run from its root. Only NumPy and MuJoCo are needed for the native replay check. The package includes seed 00 for every task. The workstation release has all seeds.

```bash
uv run --python 3.12 --with mujoco==4.0.2 --with numpy==2.5.1 scripts/shared_scenes/native_replay.py release/handover 0
```

Append `--show` for the native viewer. Exact replay can fail on a CPU or MuJoCo build with different floating-point behavior. The compact paired data download contains all split archives and manifests. It omits the raw trajectories, which stay on the workstation. The full `verify` command requires those trajectories.

## Reference outcomes

Each row uses the same four fresh seed numbers 27–30, with independent perturbations by layout. Counts are descriptive. A four-attempt comparison cannot establish performance on unseen robots or layouts.

| Scene | Primary interaction | Holdout pass |
|---|---|---:|
| place | Pinch, lift, translate and release a free block | 4/4 |
| cylinder | Keep a round part upright and let it settle | 0/4 |
| stack | Seat a cube on another free body | 4/4 |
| carry | Two arms share the load of a beam | 2/4 |
| socket | Seat a peg between four walls with 3 mm side clearance | 4/4 |
| divider | Clear a 64 mm obstacle during transfer | 4/4 |
| payload | Carry a beam with a loose block balanced on top | 3/4 |
| push | Push the first slider into the second and position both | 4/4 |
| baton | Transfer a smooth bar from one end grip to another | 0/4 |
| drawer | Pull a loaded tray on a passive prismatic joint | 4/4 |
| load | One arm opens the tray, then its partner loads a block | 4/4 |
| handover | Hand off a flanged extrusion in the air | 4/4 |

The cylinder reached the goal within 1.4 mm on all four attempts. It continued to rock beyond the velocity threshold. The smooth bar pitched under gravity and the receiver missed. The flanged part has four additional physical ledges. The receiver approaches 2.3 mm lower to account for sag observed in development. Its peak holdout penetration was 0.45 mm. These two tasks differ in both geometry and approach height. They do not isolate either effect.

All eight beam transports ended within 1.4 mm. Both arms met the support criterion for 90–94% of transport. Three failed the continuous 300 ms requirement. Keep those strict failures visible. Check the duration and individual loads before changing this metric.

## What is shared

The scene builder imports the Newton Assets FR3 with its original Franka Hand, at Newton Assets f8fb7abcbeba2318814a74f3eeb02780ad7925d6. The model comes from franka_description d9841cf. The release manifest hashes the URDF and 19 referenced mesh files. The original visuals, finger collision boxes, mass, inertia, joint frames, limits and passive damping remain in the asset. Self-collision is enabled. The bench, barriers, free objects, extrusion and drawer are designed primitives. The drawer uses a single passive slide to model a guide. There is no detailed rail or latch mechanism.

The URDF does not specify a servo controller. Each arm uses seven position servos and two finger position servos. MuJoCo also enforces a soft finger mimic equality. The targets for the fingers are symmetric. This is a simulation controller, not a reconstruction of Franka firmware. Arm gains follow Newton's IK cube stacking example. Finger gains are 600 N/m and 10 N s/m. Cartesian waypoints use quintic timing. Damped least squares IK runs every 4 ms and a clamped spline produces 1 ms targets. The controller adds desired velocity times Kd/Kp and the arm bias force divided by Kp. No object pose edits, grip welds, suction, forced releases or external object forces occur after initialization.

Native integration uses implicitfast, a pyramidal cone, dense Jacobians and Newton with 100 and 50 iteration limits for the solve and line search. The 1 ms step and common contact settings are design choices. The first solref value is 6 ms. The first two solimp values are 0.98 and 0.995. Development exposed grip loss and excessive penetration at 5 ms with the importer defaults. These parameters have no hardware calibration. The display samples every 20 ms. Scores use every native step.

## Data layout and pairing

Each task directory includes model.json, native.mjb, topology.xml, an audit table, full trajectories named by seed and six split archives with manifests. Use native.mjb for exact replay. The text XML rounds geometry and inertia. It provides topology for the reduced buffers. The archive uses already assembled rows. Do not regenerate the objective from rounded XML.

| Seed | Use | Episodes | Windows |
|---|---|---:|---:|
| 00 | Development and tuning | 12 | 240 |
| 01–16 | Training candidates | 192 | 3,840 |
| 17–20 | Validation | 48 | 960 |
| 21–24 | Initial test, inspected during development | 48 | 960 |
| 25–26 | Stress, signed 13 mm lateral aim error | 24 | 480 |
| 27–30 | Fresh holdout after controller changes | 48 | 960 |

Nominal trials vary pickup position by up to 12 mm per axis, aim by up to 1.5 mm and duration by a factor in [0.94, 1.14]. The drawer handle stays on its guide. Drawer perturbations move the cargo. These splits share layouts and nominal paths. They cannot measure generalization to new shapes or robot families.

Each trajectory supplies 20 disjoint 12-step windows. Selection includes one start inside each phase, contact transition candidates and randomized remaining starts. No split shares an episode. Each packed frame stores seed and native step. Full recordings retain control, state, warm start, acceleration, joint effort, contact diagnostics and phases. They do not contain a full contact manifold at every step. Recompute that from native.mjb.

```python
from pathlib import Path
from adapters import MaximalBatch, maximal_source, paired_ids, reduced_window

folder = Path("release/handover")
window_ids, frame_ids = paired_ids(folder, "train", include_flagged=False)
# The caller supplies independent networks and a Warp device. Choose the same window positions.
reduced = reduced_window(folder, reduced_net, device, window_ids[:4])
batch = MaximalBatch(maximal_source(folder), maximal_net, 4, "cuda:0")
sim = batch.reset(frame_ids[:4])
```

- Reduced uses RecordedWindow and RecordedProblem. It stores M, smooth acceleration and force, qpos, warm start, row counts, type, J, D, aref and friction loss. Arrays use float32 or int32. The native reference uses double precision. Window history resets at each window start. Across all 46,080 training frames the check compares row data, the dense objective and its gradient at two accelerations. It also exercises the network. Set G2_CHECKPOINT to select a compatible G2 checkpoint. Without it the test uses seeded initial weights.
- Maximal uses the runtime's Source, NewtonCollider and RigidSim. Poses are body origins with xyzw rotations. MJ Jacobians give linear COM velocity and angular velocity in world axes. At reset, the adapter translates to COM and rotates spin into body axes. The two empty moving frames per arm are removed to avoid false kinematic anchors. Shapes on a common native weld group cannot collide with each other. The fixed zero-mass base stays anchored. Newton emits a warning for that fixed base during condensation.
- The maximal check uses independent Newton FK at all 3,840 training window starts. It runs collision detection, energy, one network iteration and backward at every training window start, four worlds at a time with seeded initial weights. Its soft joint, contact, friction, inertia floor and actuator handling differ. It does not reproduce the native finger equality, dry joint friction or torque clamps. Symmetric finger targets alone cannot guarantee matched motion. MaximalBatch resets to a recorded state with its current targets. It does not implement a closed-loop maximal controller for the full task. The two paths share inputs and initial states. They have separate objectives and histories.
- Training candidates include 16 smooth-bar attempts flagged for penetration. The explicit unflagged selection returns 3,520 windows across 11 layouts. It keeps task failures that passed the physical checks. The complete split retains all 3,840 windows. Nothing is automatically added to a trainer or a default checkpoint.

## Verification on the collection machine

Two independent productions matched on all 2,837,740 reference steps. A separate native replay matched qpos, qvel, warm start and acceleration on every step. A test of 128 sampled frames per task was expanded to the complete training split.

For each reduced frame the checker compares every packed row and the native arrays after transfer. It evaluates the objective at the warm-start candidate and after adding 0.75 to all accelerations. A dense CPU calculation handles equality rows, bounded friction loss and unilateral rows separately. The maximum scaled cost difference was 2.87e-6 and the maximum scaled gradient difference was 3.26e-6 or less. See check_reduced.py for denominators. This comparison uses the same float32 inputs on both sides. It does not bound the integration error of a learned solve. The G2 checkpoint used for this check had SHA-256 `8740e2177b3dd10a50e52d0f57629d474d7af99d962b8d628ebb1cb05b606dd9`.

Maximal forward kinematics agreed within 1e-6 per component for position, unit quaternion up to sign, COM velocity and spin. At all 3,840 window starts the maximal objective, proposed iteration and backward pass were finite. The largest initial candidate penetration was 1.59 mm, on the smooth baton. These are adapter tests. They do not measure solver convergence.

## Audit rules and limitations

See audit.py for the exact predicates. Over the last 150 ms, test goal distance, upright orientation, velocity and finger clearance. The default tolerance is 12 mm and the socket uses 3 mm. The velocity threshold is 0.03 in each object's SI coordinate, including angular rates in rad/s. During handover we require donor-only support, both grips airborne for 50 ms, then at least 100 ms of receiver support after donor release. A grip requires both fingers above 0.05 N each. Support also requires upward force above 20% of part weight. Shared beam transport requires 300 consecutive ms of simultaneous support. Force is signed in the world vertical direction on the object.

Quality flags cover excess joint travel above 1e-6 in joint units, speed or effort above 100.1% of the URDF limits, penetration over 2 mm and loaded robot contact with the bench, its own links or the other arm. The criteria are engineering diagnostics. They do not certify safety. Stress handovers 25 and 26 violate limits. Keep them out of nominal training. All smooth-bar attempts exceed the penetration threshold. The release has no deliberate robot-to-robot impact task. It does not cover varied robot families, deformables, hardware latency, perception or real robot data.
