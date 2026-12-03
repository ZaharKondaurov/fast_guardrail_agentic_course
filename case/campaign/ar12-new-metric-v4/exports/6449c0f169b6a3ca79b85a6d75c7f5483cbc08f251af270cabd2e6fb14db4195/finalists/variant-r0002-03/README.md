# variant-r0002-03 — length-aware dense stylistic features

Parent: `variant-r0001-01` (hashed word 1–2 + char_wb 3–5 n-gram L2 logistic
regression with strict 4-gram early-exit rules).

## Change

The parent's hashed n-gram vector is augmented with 18 dense stylistic
features computed from the raw message text:

- character length, log length, word count;
- uppercase ratio, digit ratio, non-ASCII ratio;
- punctuation counts: `!`, `?`, `.`, `,`, `:;`, quotes, brackets, `/\|`;
- newline count;
- URL presence, email presence;
- long-document indicator (`len > 800`).

The dense block is standardized on the fitting rows and scaled by
`alpha / sqrt(d)` so its norm is comparable to the two L2-normalized hashed
blocks. The L2 logistic regression is retrained with `C=32`, `alpha=0.3`
(selected on group-held-out 5-fold OOF over `C in {8,16,32}` and
`alpha in {0.1,0.3,1.0}`). The decision threshold is chosen on OOF by
maximizing the mean of raw and balanced F1, as in the parent. The same
deterministic preprocessing, precision-safe 4-gram early-exit rules and
`solve.py::load_classifier()` interface are kept.

A separate threshold for `>800`-character inputs was evaluated and **not used**:
per-fold optimal long-document thresholds were unstable (0.05–2.85) and a
leave-one-fold-out length-conditioned threshold never improved fold F1
(deltas ≤ 0). The global threshold is used for all lengths.

## Files

- `solve.py` — `load_classifier()` → `predict(text) -> 0/1`; reads `model.npz`
  and `rules.json`; stateless and deterministic.
- `dense.py` — dense feature extraction shared by training and inference.
- `train.py` — deterministic CPU training with resumable checkpoints.
- `model.npz` — `wcoef` (2^18), `ccoef` (2^19), `dcoef` (18), `dense_mean`,
  `dense_std`, `dense_scale`, `intercept`, `threshold`.
- `rules.json` — 435 strict 4-gram early-exit rules derived from train.
- `metadata.json` — params, OOF diagnostics, library versions, train digest.
- `training-seed.json` — campaign seed 42, training seed 2401341141.

## Training

```bash
python train.py --train-data /workspace/data/train.jsonl \
  --output-dir . --state-dir ../training-state
```

Only the 15,873 allowed train rows are used. The 256 official train-eval rows
are not used for fitting, calibration or threshold selection. Training is
deterministic: `LogisticRegression(random_state=2401341141, solver="liblinear")`,
`HashingVectorizer` without RNG, `GroupKFold` without shuffle, fixed file order.
Checkpoints are written atomically after every fold and after the final fit;
a resumed run skips completed folds and never repeats completed training.
`liblinear` is a deterministic solver without separate optimizer/scheduler
state, so the checkpoint stores the fold-level OOF progress, the final weights,
the RNG state and the data-order digest instead.
