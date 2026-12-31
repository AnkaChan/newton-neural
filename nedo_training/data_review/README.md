# Deformable training-data review

Scripts that measure the deformable training data, run weights on fixed scene
sets, and build a static site from the results. The outputs (`raw/`, and the
pages, data files, figures and videos under `site/`) are not in the repository.

Run the scripts from this folder with `PYTHONPATH=..:.`.

In this folder, "the shipped weight" is `particle_local_iso_500k`
(`configs/local_iso_500k.yaml`, step 500,000). It was the shipped weight when the
review was made. The weight that ships now is `grad_h3_logmag`; see
`../WEIGHTS.md`.

## Environment variables

| Variable | Use |
| --- | --- |
| `NEDO_DATASETS` | Folder of the data sets. Without it, the paths of the config file are used. |
| `NEDO_RUN` | Optional. Folder of the training run of the shipped weight (`weights_500000.pt`, `train.jsonl`). Only `measure_assets.py` reads it. |
| `NEDO_EXAMPLE_CONFIGS` | Optional. Folder with the configs of the five benchmark sequences. Only `aggregate.py` reads it. |

## Evaluate weights on the v2 data

Every weight runs the same scenes: the first N scenes drawn from one seed. The
metric is the residual of the implicit Euler step; there is no pass line.

```bash
# One run per scene set and weight. The default weight is the one newton-neural ships.
python rollout_v2.py --config ../configs/local_iso_500k.yaml --name old__shipped --episodes 36 --keep-states 0
python rollout_v2.py --name body__shipped --unit-share 0 --episodes 48 --keep-states 0
python rollout_v2.py --name unit__shipped --unit-share 1 --episodes 120 --keep-states 0
# Another weight: its file and the training config that holds its network section.
python rollout_v2.py --name unit__mine --unit-share 1 --episodes 120 --keep-states 0 \
    --weights <weights.pt> --network-config <config.yaml> --training-step <step>

python compare_weights.py     # table of the weights it knows (edit WEIGHTS in the file)
python render_v2.py <name>    # videos of the episodes whose states were kept (--keep-ids)
python aggregate_v2.py && python build_site.py && python serve.py
```

DAT (Divide and Truncate) is off by default. Two flags of `rollout_v2.py` turn it on:

| Flag | Pairs that DAT truncates | Scenes |
|---|---|---|
| `--self-contact-dat` | Inside the deformable surface (cloth and solids). Pinned vertices are not truncated. | All |
| `--rigid-deformable-dat` | Between the deformable surface and the rigid parts (grippers, colliders, ground). A rigid part waits when DAT cuts its move; the step metric `body_lag` is how far it is behind [m]. | Unit tests only, not the human body |

`rigid_dat.py` holds the rigid-deformable DAT. `index.json` records both flags.

Runs are not bit-reproducible: a rerun can move the count of finished scenes by
one or two.

For checkpoint comparisons, run `rollout_v2.py --r-rel` with the fixed v2
recipe and seed 20261213. Use 48 body and 120 unit scenes, 12 slots and
128 frames. Compare the remaining free gradient as `100 * r_rel` percent on
matched screened completions. A zero initial norm has no defined ratio.
Report completion counts, stretch, pin error, speed and sampled triangle
intersections alongside the residual. Keep the two DAT flags separate.
