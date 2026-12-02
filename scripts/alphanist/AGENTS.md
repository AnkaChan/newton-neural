# AlphaNIST optimizer comparisons

- The default pipeline comparison uses each checkpoint with its own optimizer, feature construction and history.
  Select and bind the optimizer explicitly in the replay composition root; keep the physical solve loop shared.
  Record each pipeline's compilation scope. Pipeline timings must not be attributed to the checkpoint alone.
- In the explicit weights-only experiment, instantiate one shared optimizer for both checkpoint choices. Keep
  feature construction, normalization, history, initialization, compilation and physical solve logic identical.
  Checkpoint selection may only load network
  parameters, including an explicitly documented and numerically validated output-shape mapping.
- Keep pipeline and weights-only experiments explicitly named in the CLI, result metadata and documentation.
  A newer checkpoint in the older optimizer measures replacement compatibility, not its native pipeline quality.
- Before publishing results, run the focused tests and record the checkpoint hashes, optimizer source hashes,
  compilation scope and measurement settings. Preserve superseded measurements with the reason for supersession.
