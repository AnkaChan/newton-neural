# Where cloth self-contact spends GPU time

[Measurements and interpretation](analysis.md) · [Raw samples and GPU activities](results)

This benchmark keeps the solver code at [PR #4, 951066f](https://github.com/AnkaChan/newton-neural/commit/951066fea3077f4bc02deb338ba2a5807f332f9a). It compares Newton's native Warp triangle mesh detector, the earlier Warp grid and the integrated NeDO Triton grid. It also runs [standalone NeDO](https://github.com/zhojyu/nedo/tree/7fdfb8c074c44d8257089f992e37cb431ed58933) directly.

## Reproduce

Use Linux x86-64, Git, uv, an idle CUDA GPU and a CUDA 13 compatible driver with CUPTI available. Use a full clone so Git can read the prior grid. Start in the repository root after cloning. Choose a free device in place of 0 on a shared machine.

```bash
git clone -b ankac/nedo-warp-collision-profile https://github.com/AnkaChan/newton-neural.git cloth-profile
cd cloth-profile
CUDA_VISIBLE_DEVICES=0 uv run --no-project bash scripts/cloth_profile/run.sh
uv run --no-project python scripts/cloth_profile/summary.py .cache/cloth
```

The first run downloads the locked environment and upstream code, then compiles kernels. The wrapper checks out the pinned upstream commit in a new `.cache/nedo` directory. It adds SciPy, trimesh and PyYAML only for this process. No changes to the library or lock file are needed.

For a short run append `--cases sheets --batches 2 --queries 10 --steps 3` to the wrapper command. Use `--no-trace` if CUPTI is unavailable. Use `--no-probes` to omit the generated variants. Choose a fresh `--out` directory for a different configuration. To read the supplied results on a CPU, run `uv run --no-project python scripts/cloth_profile/summary.py`.

## Inputs and checks

* **sheets** uses the PR's ASV fixture. Two offset 24 × 24 cell sheets start 3 mm apart. The bottom sheet is fixed. There are 1,250 vertices, 2,304 triangles and 3,552 edges. Margin and gap are 5 mm each. Vertex and edge rows hold 32 and 64 pairs.
* **120** and **1050** use the PR benchmark snapshots of the procedural [cloth_sphere example](https://github.com/zhojyu/nedo/blob/7fdfb8c074c44d8257089f992e37cb431ed58933/examples/configs/sphere.yaml). The five layers have 13,005 vertices, 25,000 triangles and 38,000 edges. Margin and gap are 3.5 mm each. Row capacities are 256 and 512. The step excludes the moving rigid scene. The compressed fixture stores the original FP32 rest and frame coordinates and lossless 16-bit face indices. Newton generates the edges. Both implementations use those same endpoint IDs.
* The detector tests use one world, a two-ring filter, zero rest exclusion and edge epsilon 1e-5. The standalone query uses its default row capacities of 256 and 512. We check the raw counts before reading rows and compare sorted (source, target) keys. We expand each standalone undirected edge pair into both directions. Duplicate keys, wrong row owners, overflow and any fixed-input pair mismatch fail the run. The topology-off diagnostic allows differences. Row hashes use sorted 64-bit keys, with source in the high 32 bits.
* A separate eager step checks both checkpoints against standalone detection on **that checkpoint's positions**. It records any differences. The second input can vary across solvers. Pair order, floating-point reductions and solver history can change an iterate. These checks do not establish trajectory equivalence.

## Timing boundaries

Each sample is the mean per call in a batch on one stream. We warm up 15 calls, then take seven batches of 100 queries or 20 steps. CUDA events bracket the batch. We also time the synchronized batch on the host. A separate query measurement synchronizes after each replay. All times in the JSON are microseconds. Setup, JIT compilation, correctness checks and trace collection are outside these batches.

* **bvh**, **warp** and **triton** capture the solver's self-contact checkpoint with `reset_reference=False`. Each replay refits both BVHs or rebuilds both hash grids, then fills Newton rows including counts and minima. Solver setup builds the original trees from the rest mesh even for the grid paths. The old kernel source comes from [f00bf65](https://github.com/AnkaChan/newton-neural/commit/f00bf659bf714103a3be9bc0dfd01d9d2bd3b3c9) via `git show`. Only imports change to resolve the old binary search helper and module path. We bind its detector to the same PR solver.
* **upstream** measures captured `GridQuery.run`, including the position copy and summary reductions. **pack** replays just `GridQuery.pairs` with known sizes on that input. **detect_host** measures the complete standalone `Detector.detect` call including the host summary read, allocation and packing. Use its wall time. This call can stall the stream. Its CUDA event time includes idle gaps.
* **step** captures position restore, velocity clear and a ten-iteration FP32 SolverNeDO step at 1/300 s with two contact checkpoints. As in the PR benchmark, the optimizer keeps history across replays. The only change between step paths is the detector. Standalone NeDO supplies a query reference. All reported steps run SolverNeDO.
* **directed** uses the PR's existing directed edge mode with unchanged filters. **rebuilt** measures normal refits and queries after a one-time off-clock rebuild on the snapshot. It does not include rebuilding every frame.

Each compressed JSON trace contains five separate PyTorch profiler/CUPTI replays. Each activity row gives the start relative to the first device activity in µs, duration in µs, name, stream, grid, block and registers per thread. The summary groups activities in launch order on this pinned stack and takes medians of sums per replay. It checks for two query sequences and ten self-contact force kernels in each step. Gaps between activities and profiling effects mean the trace sums can differ from batch timings.

## Diagnostic kernels

`probes.py` creates temporary source files from the pinned kernels. **raw** counts BVH leaf hits returned by the AABB iterator or grid neighbor entries before gathering geometry. **pre_distance** counts candidates just before the geometric test. **hits** keeps the distance and filter tests and counts accepted pairs without storing pairs or nearest distances. The driver checks these totals against the full path. The Triton counts cover forward edge candidates only. Its sorted exclusions occur after distance. The Warp variants check the sorted lists first.

**no_clear** suppresses the two pair array fills. We poison the arrays and verify every live entry before timing. **no_topology** skips sorted exclusions but retains shared-vertex checks. **late** moves the Warp filter lookup below the distance test. **block** changes only the prior Warp grid's row launch size. All modified paths are query-only experiments. The probes keep setup work inside the query. A cut can change compiler optimization, divergence and register pressure. Never add differences between these variants as independent stage times.
