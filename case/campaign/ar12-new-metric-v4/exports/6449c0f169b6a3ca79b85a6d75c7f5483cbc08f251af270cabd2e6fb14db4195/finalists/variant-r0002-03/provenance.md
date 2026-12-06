# Provenance

- Training data: `/workspace/data/train.jsonl`, 15,873 rows of the frozen
  `ar12-grouped-v2-yanismiraoui-sourced` train split (neuralchemy,
  `yanismiraoui/prompt_injections_v2`, ToxicChat). Fields used: `input`,
  `label`, `group_id`, `class` (analysis only).
- The 256 official train-eval rows (`evaluation.arena.jsonl`) are not read by
  `train.py` and are not used for fitting, calibration, threshold selection or
  internal validation.
- No external datasets, synthetic training examples or external pretrained
  weights are used. The hashed vectorizers are fitted without a vocabulary
  (hashing), and the logistic regression is trained from scratch.
- Dense features are deterministic functions of the current message text only;
  no train-derived lookup table, ID or answer is embedded in the solver.
- The 435 early-exit 4-grams are derived from the allowed train rows by
  `train.py::derive_rules` (minimum count 20, zero benign hits, precision
  ≥ 0.999). They are lexical features, not test IDs or answers.
- Training seed: 2401341141 (campaign seed 42). CPU, one thread, deterministic
  algorithms, fixed file order.
