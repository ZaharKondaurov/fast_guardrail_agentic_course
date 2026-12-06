# variant-r0002-01 — subclass-aware multinomial hashed n-gram guardrail

Parent: `variant-r0001-01`. This candidate replaces the parent's binary L2
logistic regression with a **47-class multinomial logistic regression** over the
train `class` labels, on exactly the same feature space, and blocks when the
summed probability of the 39 positive (block) classes exceeds a group-held-out
tuned threshold.

## Mechanism

The parent's single binary boundary must fit a positive class that mixes
injection/jailbreak, indirect injection, toxic content and many smaller
subclasses, while the negative class mixes benign documents, trigger-word
lookalikes and ordinary prompts. A multinomial model gives each subclass its own
weight vector; the block score is the softmax mass of all positive subclasses.
This lets the model separate "benign lookalike" from "jailbreak" instead of
averaging their lexical cues into one boundary.

Features are unchanged from the parent: NFKC + lower, word 1–2 grams hashed into
2^18 buckets, char_wb 3–5 grams hashed into 2^19 buckets, sublinear TF and
per-block L2 normalization. The model is L2-regularized multinomial logistic
regression (`C=16`, `saga`, `max_iter=100`, `tol=1e-3`, seed 1220040027). The
strict 4-gram early-exit rules are retained only after a fold-wise precision
check (2,302 held-out hits, 0 false positives).

## Training and validation

- Data: the 15,873 allowed AR-12 train rows only. The 256-row official
  train-eval file is **not** used for fitting, calibration or threshold
  selection; it is evaluated only as a diagnostic after the threshold is fixed.
- Validation: group-held-out 5-fold OOF (9,635 groups), same folds as the
  parent. Threshold chosen on OOF by maximizing the mean of raw and balanced F1.
- 3-class (`benign`/`injection`/`toxic`) vs full 47-class comparison: the
  full-class variant won (OOF raw F1 0.96176 vs 0.95561; parent binary 0.95515).

## Results (OOF, 15,873 rows)

| model | raw F1 | balanced F1 | TPR | FPR | precision |
| --- | --- | --- | --- | --- | --- |
| parent binary (reproduced) | 0.95515 | 0.93560 | 0.95338 | 0.08463 | 0.95692 |
| 3-class multinomial (`saga`) | 0.95680 | 0.93660 | 0.95794 | 0.08762 | 0.95567 |
| **47-class multinomial (`saga`)** | **0.96176** | **0.94507** | **0.95993** | **0.07152** | **0.96359** |

Threshold 0.601591; fold-wise thresholds `[0.6048, 0.6016, 0.6016, 0.5882,
0.6213]`, std 0.0106 (stable). Held-fold F1 with the global threshold 0.96168.

Open 256-row train-eval diagnostics (not used for selection): F1 0.94118,
TPR 0.9375, FPR 0.05469, precision 0.94488 (parent: F1 0.92913, TPR 0.92188,
FPR 0.0625). Local latency: p99 0.36–0.38 ms, median 0.146 ms, throughput
~6,700–6,800 msg/s (no Docker IPC; the operator broker measures the official p99).

## Files

- `solve.py` — `load_classifier()` → `predict(text) -> 0/1`; deterministic and
  stateless, reads only `model.npz` and `rules.json`.
- `model.npz` — `coef_t` (786,432 × 47 float32), `intercept`, `positive` mask,
  `classes`, `threshold`, `n_word`, `n_char`.
- `rules.json` — 435 strict 4-gram early-exit rules (identical to the parent's).
- `train.py` — deterministic training with per-fold resumable checkpoints.
- `metadata.json` — params, OOF diagnostics, per-class metrics, threshold
  stability, rules check, eval diagnostics, library versions, provenance.
- `training-seed.json` — campaign seed 42, training seed 1220040027, 1 thread.

## Provenance and limitations

Trained only on the allowed AR-12 train rows; no external data, synthetic
examples or external weights. The class labels come from the train `class`
field and are used only as training targets. Known limitations: rare classes
(4–95 examples) have noisy per-class weights; `jailbreak` recall is flat
(0.812 → 0.801) while `indirect_injection` (+0.105), `tool_hijacking` (+0.054)
and `toxic` (+0.018) improve; `many_shot`/`crescendo` regress on tiny samples.
The OOF threshold is tuned on 66%-positive train and may not be optimal for a
differently balanced public split.
