# Cloth self-contact on an NVIDIA L40

**Most of the native query time is in the two kernels that walk the BVHs and process candidates.** On five layers at frame 120, they used 1,458 µs of a 1,680 µs query. Refitting both trees and computing bounds took 44 µs. Clearing the output arrays mattered, but skipping both pair clears still left 1,477 µs. The integrated Triton grid took 238 µs including both builds. A change to the hash grid alone explains only a small fraction of that gap.

[Reproduce and inspect the traces](README.md) · [Raw measurements](results) · [Pinned environment](results/env.json)

## Query and step

Median CUDA event times over seven warm batches on one idle L40. The host driver was 570.158.01 with CUDA 13.0 compatibility libraries (580.196.11). The run used Newton 1.8.0, Warp 1.19.0, PyTorch 2.15.0+cu132 and Triton 3.9.0. All three solver paths use the same FP32 SolverNeDO at `951066f`. The middle column in each group substitutes its previous Warp grid from `f00bf65`. The last uses the PR's adaptation of the standalone Triton grid at `7fdfb8c`.

| Input | BVH µs | Warp grid µs | Triton grid µs | BVH step ms | Warp grid step ms | Triton grid step ms | BVH / Triton query, step |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two sheets | 232.9 | 190.8 | 70.0 | 1.890 | 1.813 | 1.564 | 3.33×, 1.21× |
| Five layers 120 | 1,680.2 | 1,536.0 | 237.8 | 7.708 | 7.434 | 4.797 | 7.07×, 1.61× |
| Five layers 1050 | 1,718.9 | 1,490.2 | 222.0 | 7.738 | 7.282 | 4.729 | 7.74×, 1.64× |

Each step trace contains two queries. Twice the isolated query saving predicts 0.326, 2.885 and 2.994 ms saved. We saw 0.326, 2.911 and 3.009 ms. At frame 120 the ten self-contact force kernels took 283 µs for both BVH and Triton. Other device work outside those kernels and the two queries took 4.06 and 4.04 ms. The change in query time explains nearly all the change in step time.

## Peripheral costs

**Standalone call boundaries matter.** The upstream query writes undirected edge hits and builds offsets and a summary. The PR writes directed Newton rows and minima. For each fixed input, we measured standalone NeDO separately with the same positions, connectivity and filters.

| Input | Upstream GridQuery.run µs | Fixed-size flat pack µs | Detector.detect host µs |
|---|---:|---:|---:|
| Two sheets | 104.2 | 5.2 | 259.4 |
| 120 | 236.5 | 10.3 | 386.9 |
| 1050 | 220.9 | 10.1 | 373.5 |

The public host call waits for the summary, allocates and packs. On the small case the whole call exceeds the native graph query. Its excess over the two captured pieces is about 150 µs across these inputs. That residual combines Python dispatch, waiting and allocation. The PR avoids this path. Synchronizing each solver query replay added about 7–13 µs over batched events across the three detectors. The measured gap persists in CUDA graphs without per-call synchronization.

**Output clears scale with capacity.** At frame 120 the native detector initializes about 182 MB of pair storage per query. It writes two int32 values per slot, with 256 slots per vertex and 512 per edge. Suppressing only the pair fills saved 204 µs for the BVH and 202 µs for the Warp grid. The same change saved about 3 µs each for the sheets. These changes include any downstream cache effects. All live pairs remained valid after we poisoned unused storage. Other consumers may require sentinel values. The test only checks counted rows.

## What ran on the GPU

Median sums of kernel and memory activity durations in µs over five separate traces per path. Build covers AABBs and refit or grid initialization, centers, keys, scan and sort. Layout is input primitive packing. I/O covers row setup or the upstream input copy and output summaries. Vertex–triangle (VT) and edge–edge (EE) each fuse traversal, candidate processing, distance tests and output. Each row excludes launch gaps.

| Input | Path | Build or refit | Layout | I/O | Fused VT | Fused EE |
|---|---|---:|---:|---:|---:|---:|
| Sheets | BVH | 29.4 | 0 | 3.9 | 87.0 | 112.2 |
| | Warp grid | 54.3 | 0 | 4.1 | 24.0 | 104.6 |
| | PR Triton | 49.4 | 3.3 | 2.8 | 4.5 | 6.1 |
| | Upstream | 62.2 | 3.4 | 21.3 | 4.4 | 6.0 |
| 120 | BVH | 44.2 | 0 | 176.8 | 517.7 | 940.3 |
| | Warp grid | 142.1 | 0 | 176.0 | 329.0 | 878.9 |
| | PR Triton | 112.1 | 4.8 | 2.9 | 29.0 | 78.5 |
| | Upstream | 89.7 | 5.0 | 25.6 | 29.2 | 77.3 |
| 1050 | BVH | 44.1 | 0 | 179.0 | 536.5 | 959.7 |
| | Warp grid | 142.2 | 0 | 176.9 | 321.7 | 835.2 |
| | PR Triton | 110.9 | 5.0 | 2.8 | 24.3 | 67.3 |
| | Upstream | 90.0 | 5.0 | 25.8 | 23.8 | 65.4 |

* **Native BVH** spends 85–87% of query time in the two fused kernels. EE is largest. BVH quality matters. After one untimed rebuild at the deformed positions, subsequent queries dropped to 1,228 and 1,138 µs. The small case stayed at 233 µs. The default refits a tree built at rest. This control omits the rebuild cost and gives no optimal rebuild frequency.
* **Warp grid** spends most of its time in its own fused kernels. At frame 120 the EE kernel alone took 879 µs. Both integrated grids use Warp scan and radix sort. The centers and maximum extent kernels took 28 µs in the old grid vs 4 µs in the PR. The old grid performs a global maximum per primitive. Triton reduces a tile first.
* **PR Triton** spends more time building than searching on the sheets. The named scan and radix kernels took about 9 and 28 µs there. They took 9 and 80 µs at frame 120, where the complete build and the two fused kernels cost about the same. Standalone NeDO uses torch cumsum and stable argsort. Its fused times closely track the integrated path even when the surrounding work differs.

## How far can we split the fused kernels?

Diagnostic query medians in µs at frame 120. Each variant keeps the normal refit or build and row initialization. See [the probe definitions](README.md#diagnostic-kernels).

| Path | Raw candidate count | Stop before distance | Count accepted hits | Full |
|---|---:|---:|---:|---:|
| BVH | 569 | 1,755 | 1,669 | 1,680 |
| Warp grid | 355 | 1,521 | 1,530 | 1,536 |
| PR Triton | 160 | 203 | 223 | 238 |

Counting raw BVH results still runs the AABB iterator. In the grids the compiler can count ranges without loading each primitive. At frame 120 the BVH yielded 229,036 VT and 1,493,686 EE entries. The Warp grid covered 1,510,179 VT and 23,695,570 EE entries. Triton covered the same VT entries and 11,828,785 EE entries after excluding self and the reverse direction. These are different candidate definitions. The grid still visits many more possible pairs.

For both Warp paths, processing candidates up to the distance test already costs about as much as the full query. Counting accepted hits instead of writing pairs and minima saved only 11 and 6 µs. This points to the combined cost of traversal, gathers, rejection and filtering. The BVH pre-distance variant is actually slower than the full kernel. Code generation changes with each cut, so subtraction cannot establish a separate cost for closest-point math or traversal. No hardware counters here establish the relative roles of divergence, memory stalls or register pressure.

## What the Warp control rules out

Both grids hash 27 neighboring cells into a wrapped 64³ grid with the same cell width rule. The old Warp port maps one thread to a row, loops over cells and candidates, gathers unsorted geometry and checks the sorted exclusion list before distance. Triton uses one warp per row, merges cell ranges, works in chunks of 64, reads packed geometry, specializes the query kind and filters distance hits. Its default EE query tests each pair once and uses atomics to write both directions. The distance implementations also differ.

* Forcing directed Triton raised the query from 70 to 70, 238 to 289 and 222 to 262 µs. Avoiding duplicate tests helps on larger inputs. Directed Triton remains much faster than the old grid.
* Changing the old Warp row block size from 256 to 32, 64 or 128 yielded 1,565–1,634 µs at frame 120. Moving sorted filters after distance yielded 1,424 µs. Removing sorted filters yielded 1,302 µs but added 439 VT and 3,142 directed EE entries. That diagnostic changes the physics.
* The remaining gap cannot be assigned to programming language. The next controlled comparison would give Warp the packed layout and one cooperative warp per row, keeping the directed work, distance formula, filters and outputs fixed.

## Correctness and scope

| Input | VT | Directed EE | Peak VT / cap | Peak EE / cap |
|---|---:|---:|---:|---:|
| Sheets | 4,608 | 27,454 | 4 / 32 | 8 / 64 |
| 120 | 54,366 | 335,756 | 24 / 256 | 41 / 512 |
| 1050 | 38,079 | 230,516 | 24 / 256 | 41 / 512 |

All fixed-input pair sets matched upstream after expanding EE. No duplicates or overflow occurred. The separate step checks also matched upstream on each checkpoint's own positions. At frame 120 the three second checkpoints had 333,972, 333,984 and 333,994 directed EE entries. Solver iterates can differ even with exact initial pair parity.

These are fixed cloth snapshots on one GPU. They do not measure a moving rigid scene, a long rollout or large variations in element size. A single stretched primitive can enlarge every grid cell. Hash wrapping, crowding and overflow can change the result. The sample ranges in [the raw batches](results) describe repeatability on this run only.
