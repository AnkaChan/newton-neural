# HARP for the shared rigid scene collection

This local extension adds the Rizon4s arm and Sharpa Hand to the [shared scenes](../README.md). It uses the [HARP project](https://harp-dexterity.github.io/) and its [pinned publication](https://github.com/harp-dexterity/harp-dexterity.github.io/tree/41bc03e543fa0682be6f08609fd160d178120ffd). The pin covers the published website. It cannot cover unreleased training scenes or simulators.

## Review a recording

Run these commands from this directory on the collection machine.

```bash
./run.sh list
./run.sh serve
```

Open [the viewer](http://127.0.0.1:18744/review/). Select an episode, drag to orbit, seek by physics step or show the collision shapes. Try [nine pegs](http://127.0.0.1:18744/review/?episode=fmb9/0), [an assembly with all four legs seated at the end](http://127.0.0.1:18744/review/?episode=furn4/26) and [an assembly with three](http://127.0.0.1:18744/review/?episode=furn4/0). The player reads the recorded pre-step poses. The last displayed pose precedes the final integration. The summary comes from the original controller after the final step.

```bash
./run.sh rerun surface/0
./run.sh verify
./run.sh consumers --names fmb9 --indices 0
```

The first command reruns a policy in an independent folder and compares bytes. The second checks the source mirror and generated file hashes, then repeats the CPU checks for all sampled solves. The last command runs both GPU consumers on one attempt. Rebuild the catalog after changing any checked files. GPU results can differ slightly across runs.

## What is in the bank

The default bank is `harp/` beside the repository. The 1,831 upstream Git blobs occupy 6,459,193,893 bytes. The mirror includes all four ONNX files, controller code, textures, meshes, recordings, site files and 609 MP4s. The three MJCF packs contain three XML documents and 542 named mesh entries. There are 499 distinct contents including the XML files. The bank retains each occurrence. The viewer links to individual files under `models/`.

| Key | Policy | Starts | Velocity DOFs | Recorded outcome |
|---|---|---:|---:|---|
| surface | surface-u13800 | 57 | 35 | 25 reached at least one goal |
| shared | sharedtask-u5400 | 57 | 35 | 41 reached at least one goal |
| fmb9 | fmb9-u4000 | 32 | 89 | 12 completed nine insertions |
| furn4 | furn4_antistall_u2000 | 64 | 59 | 17 upstream full successes, one of these ended with four legs seated |

These are HARP teacher outcomes from one capture per configuration. They do not measure NeDO success. The two reposing policies use identical starting poses for each object ID. The 57 entries include 18 cuboids, 18 capsules, nine cylinders, six spheres and six cones. The robot has seven arm and 22 hand DOFs. Reposing adds one free object. Insertion adds a free board and nine pegs. Assembly adds a free tabletop and four legs. The assembly script holds the reset pose briefly and zeros tabletop velocity outside the flip. The window table marks these velocity resets. Do not treat them as uninterrupted free dynamics.

The observer uses the original policy and control routines with manual worker scheduling. The local seed is 122800 plus the start ID. Reposing has a 600-tick observation cap and the other tasks have a 6,000-tick cap. Native terminations can end a recording earlier. Each 60 Hz tick contains four MuJoCo substeps. The raw series has 1,166,260 substeps, including out-of-bounds events, timeouts and failures.

For each attempt the sampler divides time into 12 intervals. It alternates between the interval midpoint and the largest change in constraint row count. Each selected window contains 12 consecutive physics steps. The 2,520 windows contain 30,240 solves. This sample favors contact transitions. It does not represent their natural frequency. The largest sampled MuJoCo contact depth was 25.26 mm in surface/51. Inspect the depths in `windows.csv` before choosing a sampling distribution.

I assigned provisional splits by start ID modulo ten after collection. Remainders 0–7, 8 and 9 select training, validation and test. Both reposing policies stay together. This gives 172, 19 and 19 attempts. These splits share robot assets and task families. They are unsuitable for claims about unseen robots or a blind benchmark.

## Read the data

- `review/{assets,members,episodes,windows,tracks}.csv` indexes the source tree, pack entries, attempts, paired samples and motion references. The catalog retains every attempt. The SHA256SUMS file covers the generated data. The source verifier checks each original Git blob ID.
- `records/<group>/<id>.{json,bin}` stores little-endian float64 rows in the metadata field order. The observer reads qpos, qvel, warm start, controls, applied generalized force, mocap pose, last action and controller phase before each step. It reads acceleration, contact count and constraint count after the call. Phase records tick, active part or primitive, goal, reset hold, flip and time. Unavailable indices use -1.
- `assembly/` stores the time map and native mass matrix, Jacobian, row parameters, contact frames and friction, smooth and actuator forces, reference constraint forces and link kinematics. The original MuJoCo WASM build reassembles the sampled states. Desktop MuJoCo changed contacts in probe cases. It is used for model topology and Newton conversion only.
- `reference/` contains 142 decoded tracks, including camera variants. These include nut and bolt, hammer, lateral insertion, plates, carry, assembly and reposing. The 64 paired ADEPT and HARP pingpong attempts include measured joint velocities and torques. The decoder checks integrated work against the original per-attempt values. The remaining media and overlays stay in the source mirror. No video or partial track is used as a solver label.

With the paths in the [training data guide](../../../nedo_training/rigid_data/README.md), use the same episode and packed starts in both consumers.

```python
from pathlib import Path
from harp.scene_io import paired_windows
from harp.elliptic import ReducedBatch
from harp.maximal import maximal_source
from adapters import MaximalBatch

for ep, starts in paired_windows(Path(bank), "train"):
    source = maximal_source(ep)
    maximal = MaximalBatch(source, maximal_network, 1, "cuda:0", timestep=ep.cfg["dt"])
    for start in starts:
        sim = maximal.reset([start])
        reduced = ReducedBatch(ep, [start], device="cuda:0")
        # For a time sequence, use packed indices start through start + 11.
```

The two interfaces expose aligned data. They do not replace either trainer's default sampler. See `consumers.py` for executable forward and backward checks. A shared G2 module can be passed as `weights` to `ReducedBatch.bind`. Each batch has its own history. The check starts with fresh history and one direct acceleration update per window. It uses the direction times the exponential of the predicted log scale, with no line search. The G2 check used checkpoint SHA-256 `8740e2177b3dd10a50e52d0f57629d474d7af99d962b8d628ebb1cb05b606dd9`. The maximal network uses seeded initial weights. Neither check updates weights.

### Fidelity limits

The reduced evaluator keeps the native elliptic cone and four-dimensional active contacts. It evaluates the fixed acceleration problem in float64 using Torch. Its cost omits an additive constant. The checks compare forces at native and zero acceleration, the generalized constraint force, the gradient against autograd and smooth force balance. Each error is the largest component discrepancy divided by the greater of one and the largest absolute reference component per world. These checks cover fixed states. They do not establish closed-loop parity.

The maximal adapter retains active collision pieces and filters, welded frames and original inertia inputs. It omits inactive object variants and the nonphysical mocap goal from the Newton collision model. It converts subtree velocities to link COM velocities. It reads the saturated native actuator torque, adds the applied force and solves for an equivalent PD target at that instant. It checks the derived torque against the original actuator limits. Saturation occurred on 14,170 sampled steps. This target does not reproduce controller feedback or force limits at another state. Newton corrects some inertia tensors and the maximal runtime floors principal moments at 1% of the largest moment or 1e-9, whichever is greater. Collision detection, joint and contact energies, friction losses and integration also differ. The maximal depth column covers window starts only. The native depth column covers every sampled step.

## Rebuild in a new directory

Set `HARP_BANK` to an empty directory outside Git. Set `SCENE_PYTHON`, `SCENE_RUNTIME`, `MAXIMAL_RUNTIME`, `G2_CHECKPOINT`, `PW` and `CHROME` for the relevant runtime and browser tools. The consumers command requires G2_CHECKPOINT. PW is the Node Playwright package directory. CHROME is the headless Chromium executable. Collection also uses Node, curl and uv. Python needs NumPy, SciPy, MuJoCo, Newton, Warp and Torch. The maximal check uses the separate rigid training runtime. The GPU checks require CUDA.

```bash
./run.sh fetch
WORKERS=8 ./run.sh collect
WORKERS=6 ./run.sh assemble
./run.sh reduced
./run.sh consumers
./run.sh catalog
./run.sh verify
```

Collection and assembly skip completed metadata entries. Use a fresh bank when changing capture code. The upstream publication includes third-party notices. I found no project-wide license for the HARP assets and policies in this snapshot. Keep the mirror and generated recordings local pending clarification. The repository contains our tooling and documentation only.
