# Controlled checkpoint comparisons

- Instantiate one shared optimizer for both checkpoint choices. Keep feature construction, normalization, history,
  initialization, compilation and physical solve logic identical. Checkpoint selection may only load network
  parameters, including an explicitly documented and numerically validated output-shape mapping.
- Do not select a different optimizer implementation from a checkpoint name. Version-specific optimizer comparisons
  are separate experiments and must not be presented as checkpoint-only results.
- Before publishing results, run the focused tests and record the checkpoint hashes, shared optimizer source hashes,
  compilation scope and measurement settings. Preserve superseded measurements with the reason for supersession.
