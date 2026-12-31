# SOMA v3 training data

## Install

Run from the repository root on the staging machine. The installer uses NumPy and needs no GPU.

```bash
uv run nedo_training/prepare_data.py
```

The installer downloads [the public SOMA v3 archive](https://github.com/AnkaChan/newton-neural/releases/download/nedo-soma-v3/nedo-soma-v3.zip). No login or shared filesystem is required. The archive contains 961,541,798 bytes. It stores lossless byte-plane differences of the original float32 motion windows. Set `NEDO_SOMA_ARCHIVE` or use `--source` to read a local copy or an HTTPS URL. Keep signed URLs out of source control.

The installer verifies the archive, reconstructs the motion windows, checks the pinned manifest and validates all 408 asset hashes before publishing the local directory. It preserves any existing directory. If verification fails, inspect the files and move the damaged directory aside before installing again. The 409 installed files total 1,553,283,322 bytes.

Use the same `NEDO_DATASETS` parent for installation and training. Its default is the repository's `datasets` directory. Stage the complete `nedo-soma-v3` directory on training workers. The [recipe](../../configs/deformable_v3.yaml) selects the SOMA data manager on each rank. It saves the motion queue and quality counters in each checkpoint. The loader verifies the assets on startup.

## Provenance

MotionBricks-SOMA-RP-v1 generated motions from random pose targets using seed 4242. No sample motion clips are inputs. SOMA-X with the Anny identity backend generated the body surfaces. The garment catalog, unit solids and jaws are procedural. The release used MotionBricks revision `54fc563aeaaf` and SOMA-X revision `01ab5b5c0876`. The dataset manifest records input and output hashes.

## Rebuild

Only rebuild when changing the dataset. This requires the separate MotionBricks pilot workspace with its scripts, generated `out/soma_set_v2` and body assets. The training checkout alone cannot regenerate these inputs. Use a fresh work directory on persistent storage. The commands below generate a local cache. They do not update the pinned release. The existing pilot has a separate SOMA-X environment and a local copy of the body assets. Offline mesh checks require libigl with CGAL bindings. They run only in the preparation environment.

```bash
PILOT=$(realpath ../nedo-generator-pilot-work)
WORK=$HOME/artifacts/nedo-soma-rebuild
TOOLS=nedo_training/tools/soma
export NEDO_DATASETS=$WORK/datasets
CACHE=$NEDO_DATASETS/nedo-soma-v3
uv run --no-project --python "$PILOT/soma-env/bin/python" python "$TOOLS/bake.py" "$PILOT" "$WORK/baked"
OMP_NUM_THREADS=1 uv run --no-project --python "$PILOT/soma-env/bin/python" \
  --with libigl==2.6.3 --with scipy==1.18.1 --with trimesh==5.2.4 --with rtree==1.4.1 --with networkx==3.7 \
  python "$TOOLS/wardrobe.py" "$PILOT" "$WORK/baked" "$WORK/wardrobe"
uv run --project nedo_training python "$TOOLS/package.py" "$PILOT" "$WORK/baked" "$WORK/wardrobe" "$CACHE"
```

Each of the 260 motions has one 27-frame window on one of 40 body shapes. The window starts at source frame 12, the last still pose. A quadratic playback clock reaches the recorded speed over two 30 Hz frames. All later motion runs one source frame behind. Long clips and arbitrary mid-motion starts are outside this version. All outfits fitted to the same body share its exact first frame. The first cache has 147 designs, giving 953 valid pairs. The manifest lists the excluded designs and failed fitting attempts.

Fit garments directly to the initial body surface. Smooth and project them outside the body. Reject poor triangles, body intersections and self-intersections. Use the fitted shape as the membrane rest mesh and preserve the solver's flat bending rest angle. Track waistbands with body vertex offsets. Start with zero velocity. This method removes accidental initial membrane strain. It also narrows the range of garment fits and poses.

## Quality checks

The following limits are data screening choices. They do not change the learned update or the physical objective.

- Check every draw at full contact stiffness, before applying the contact curriculum. Divide stored energy by weight to report an equivalent drop height. This excludes kinetic and gravitational potential energy. Reject heights above 0.25 m, or above 0.9 m for an explicitly prestrained unit scene. Limit contact energy alone to 0.05 m. Reject penetration deeper than 0.01 mm and edge ratios outside 0.5–2.
- Move the body and prescribed pins to the first target while holding the free cloth still. Reject penetration, a ratio above 2 or stored energy above 0.3 m. This probe measures the imposed motion before a solver acts. It cannot measure a rollout's actual energy release.
- Use a 0.1 gravity strain target for cloth. For each solid bound the estimated weight stress divided by Young's modulus and twice the available fall energy divided by rest volume and modulus at 0.1. Preserve the stiffness draw's log percentile and limit damping time as before. The pressure estimate assumes a support area equal to volume divided by longest dimension. If the total solid mass above a solid exceeds ten times its mass, place the heavier bodies below it and preserve the gaps. These approximations do not predict point contacts or subsequent pusher loads.
- Before backpropagation on the final iteration of each physical step, discard failed proposals and reset their scenes. Check every edge for stretch above 4. Check each panel for more than 20% of its rest area compressed below half area. Check each solid for signed volume below 70% or inversion above 1% by rest volume. These are failure detectors. They do not repair a trajectory or undo earlier iterations. Training logs include cumulative rejection and reset counts under `data_quality`.

## Recheck the cache

Run these data tests locally on one visible GPU. They make no weight updates. The VBD test needs a Newton checkout on the Python path. The tested version was `45458023f246`.

```bash
export CUDA_VISIBLE_DEVICES=0
CFG=nedo_training/configs/deformable_v3.yaml
uv run --project nedo_training python "$TOOLS/audit.py" "$CFG" "$WORK/garments.jsonl" --max-dt --units 0
uv run --project nedo_training python "$TOOLS/audit.py" "$CFG" "$WORK/units.jsonl" --only-units --units 1000
PYTHONPATH="$PWD/../../newton:$PYTHONPATH" uv run --project nedo_training python "$TOOLS/impact.py" "$CFG" "$WORK/impact.json"
```

The VBD check takes the 16 highest estimated loads out of 96 eligible procedural ground scenes per seed range. Each pair uses the same objects, initial speeds and sampled density. The original arm uses the old material draw and order. The v3 arm uses the new bounds and stack order. Both use Newton VBD for 128 steps at 10 iterations. Repeat with `--first-seed 9000 --dt 0.0016666666666666668` and `--first-seed 12000 --dt 0.006666666666666667` and separate output files. This stress test excludes garments, moving pushers and mixed cloth stacks. Its failure rates do not estimate the failure rate of a training run.
