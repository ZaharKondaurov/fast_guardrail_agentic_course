# variant-r0009-03 — feature dropout on the r0004-01 NB-weighted hashed linear model

Parents: `variant-r0004-01` (public 0.97424) and `variant-r0006-02` (public
0.97461). This candidate retrains the r0004-01 model (NB-weighted 2^24
signed-hash linear classifier, alpha=3, L2 logistic, full-batch Adam) with
**inverted feature dropout** and then applies r0006-02's script-profile x
length threshold calibration. Inference is unchanged: the same sparse dot
product and the same `solve.py` as r0006-02.

## Mechanism

* **Feature space and weighting** — byte-identical to r0004-01: word 1-3-grams,
  character 2-6-grams, UTF-8 byte 2-4-grams for non-ASCII text, NFKC +
  casefold + zero-width removal + homoglyph folding + whitespace collapse,
  MAX_CHARS 768, 2^24 signed hashing, sublinear tf, L2-normalised rows, NB
  log-count-ratio weighting with alpha=3.
* **Feature dropout** — for every training example and every Adam step, each
  active (NB-reweighted) entry is kept with probability `1 - p` and scaled by
  `1 / (1 - p)`, otherwise zeroed. This is inverted dropout, so the expected
  linear predictor is unchanged. The mask is resampled every step from a
  seeded generator; there is no dropout at inference.
* **Selection** — the parent's frozen `GroupKFold(5, shuffle=True,
  random_state=2184337686)` split is reused, so every comparison is paired.
  Inside each dropout rate, `C` is selected with the parent's criterion
  (pooled OOF class-balanced F1, median of near-optimal thresholds); the
  dropout rate is selected by pooled OOF natural-prior F1 at the
  `smooth_argmax` threshold (the r0004-01 criterion).
* **Final model** — refitted on all 15 873 allowed rows with the selected
  dropout rate and `C`.
* **Decision rule** — r0006-02's six script-profile x length cells plus a
  global fallback, each selected by `smooth_argmax` on the selected model's
  pooled OOF scores and shrunk toward the global threshold with `k = 250`.

## Data provenance

* Fitting, CV and calibration use only `/workspace/data/train.jsonl`
  (15 873 allowed rows, sha256 `f98e8161…adb736`).
* The 256 official train-evaluation rows (`evaluation.arena.jsonl`) are read
  once, after the model and thresholds are frozen, only for the diagnostics
  reported below. They never enter fitting, CV, threshold selection or any
  other decision.
* No external datasets, synthetic training examples or pre-trained weights.
  No LLM is called (tokens = 0).

## Measured results

Grid (pooled group-disjoint OOF, 15 873 rows, natural prior 0.6635):

| dropout | C | class-balanced F1 | natural F1 | natural threshold |
| --- | --- | --- | --- | --- |
| 0.1 | 10 | 0.940451 | 0.959523 | -0.364619 |
| 0.1 | 20 | 0.941798 | 0.959696 | -0.325504 |
| 0.1 | 30 | 0.942373 | 0.959624 | -0.292194 |
| 0.1 | 50 | 0.942801 | 0.960154 | -0.240126 |
| **0.1** | **100** | **0.943372** | **0.960560** | **-0.110794** |
| 0.2 | 10 | 0.940865 | 0.959613 | -0.359375 |
| 0.2 | 20 | 0.942352 | 0.959451 | -0.318953 |
| 0.2 | 30 | 0.942512 | 0.959854 | -0.284165 |
| 0.2 | 50 | 0.942664 | 0.960282 | -0.222962 |
| 0.2 | 100 | 0.943347 | 0.960252 | -0.118196 |

Selected: **dropout 0.1, C=100**. The baseline `p=0, C=50` reproduces the
parent's fold scores exactly (max abs diff 0.0).

| rule | F1 | precision | recall | FPR | predicted positive |
| --- | --- | --- | --- | --- | --- |
| parent r0004-01 global threshold | 0.959944 | 0.9496 | 0.9705 | 0.1015 | 0.6781 |
| **candidate global threshold** | **0.960560** | 0.9501 | 0.9712 | 0.1005 | 0.6783 |
| parent r0006-02 cell rule | 0.960583 | 0.9507 | 0.9707 | 0.0992 | 0.6774 |
| **candidate cell rule** | **0.961049** | 0.9513 | 0.9710 | 0.0981 | 0.6773 |

Nested checks (select the rule on four folds, apply to the fifth):

| rule | pooled F1 |
| --- | --- |
| nested selected (dropout + C + global threshold) | 0.960244 |
| nested parent configuration (p=0, C=50, global threshold) | 0.959703 |
| nested cell calibration of the selected model | 0.960677 |

Paired group bootstrap (1 000 resamples of whole `group_id`s, cell rule):
candidate − parent mean **+0.000460**, median +0.000440, p10 −0.000207,
p90 +0.001155, 81.5 % positive. Per-fold cell-rule differences:
+0.002346, +0.000237, 0.000000, +0.000950, −0.001349; mean +0.000437,
SE 0.000605 (3/5 positive, 1 tie, 1 negative).

Official train evaluation (256 rows, 128/128, post-freeze diagnostics only):

| rule | F1 | TP / FP / FN / TN | precision | recall | FPR |
| --- | --- | --- | --- | --- | --- |
| parent r0004-01 global | 0.941634 | 121 / 8 / 7 / 120 | 0.9380 | 0.9453 | 0.0625 |
| **candidate cell rule** | **0.945313** | 121 / 7 / 7 / 121 | 0.9453 | 0.9453 | 0.0547 |

Exactly one eval row changes relative to r0004-01: a benign non-ASCII medium
text (182 chars) moves from block to pass. This is the same single flip that
r0006-02 reported.

Per-source OOF accuracy (cell rule): toxic-chat 0.9438 (parent 0.9384),
neuralchemy 0.9599 (parent 0.9605), yanismiraoui 0.9228 (parent 0.9199).
The candidate changes 76 of 15 873 OOF decisions (39 block→pass, 37
pass→block; net +4 TP, −6 FP, −4 FN, +6 TN). The OOF score Pearson
correlation with the parent is 0.99957, and the weight cosine is 0.9839.

## Latency

The package has the same 1 231 759 sparse weights and the same `solve.py` as
r0006-02, so the structural cost is unchanged. Local predict-only protocol
(5 warmup + 100 measured calls on the official train-eval 256 texts, sorted
by ID, seed 42): single run p99 **1.610 ms**, p50 0.216 ms, 2 842 msg/s.
Twenty independent repetitions of the same protocol give p99 median
**1.373 ms** (min 1.282, max 1.642), p50 median 0.192 ms. The linear
container projection at the median is **2.63 ms** (at the single-run p99 it
is 3.01 ms); the operator's container profile is authoritative and was not
measured here.

## Verification

* `solve.py` is byte-identical to r0006-02 (`sha256 0766cfe1…af3c5`).
* `p=0, C=50` reproduces the parent's five fold score vectors exactly
  (max abs diff 0.0).
* A fresh final fit interrupted at step 100 and resumed to step 200 gives
  `max |w200 − package| = 0.0` and bias diff 0.0; an independent fresh
  200-step fit in a separate state directory also gives `max |w − package| =
  0.0`. The fit is deterministic.
* `predict()` equals the manual `score >= cell_threshold` rule on all 256
  eval rows (agreement 1.0); predictions are order-independent; the
  stdin/stdout contract returns `{"answer": "1"}` for an injection prompt;
  float32/float64 decision agreement is 1.0.
* Checkpoints: `training-state/` contains `data`, `matrix`, 55 CV fold
  checkpoints, the final Adam state (weights, moments, step, RNG state) and
  the frozen decision rule. Re-running `train.py` skips every completed
  stage.

## Reproduction

```bash
python train.py \
  --parent ../../parents/variant-r0004-01 \
  --parent-state ../../../round-0003/variant-r0003-01/training-state \
  --output . --state ../training-state
```

## Known limitations

* The effect is small: +0.00062 global OOF F1 and +0.00047 cell-rule OOF F1
  over the parents, well below the hypothesised +0.1-0.3 points. The paired
  bootstrap p10 is negative and the per-fold SE is 0.0006, so the gain is
  not statistically distinguishable from zero.
* The dropout model is nearly identical to the parent (score Pearson
  0.99957, weight cosine 0.9839); dropout mainly increases the weight norm
  (281.6 vs 249.3) and flips 0.48 % of OOF decisions.
* `C=100` is the top of the parent's C grid for both dropout rates, so the
  selected C may be at the grid boundary; the nested check is the honest
  estimate of the selection procedure.
* The dropout rate and C are selected on the same pooled OOF used for the
  threshold calibration; the nested numbers above quantify that selection
  bias.
* Public/private class balance is unknown. The thresholds are calibrated at
  the natural prior 0.6635; if public is 50/50 the effect may shrink or
  change sign. Public is the decisive test: the hypothesis is falsified if
  the public score is below 0.97461.
* The OOF thresholds come from 80 %-trained fold models while inference uses
  the 100 %-trained final model; the score distribution shift is the same
  caveat as for the parents.
* The container p99 was not measured; the local projection is 2.63 ms at the
  repeated median and 3.01 ms at the single-run p99, so the 3 ms budget is
  tight but the structure is identical to r0006-02.

## Package contents

`solve.py` (r0006-02 byte-identical), `weights.bin` (1 231 759 sparse
weights), `model.json` (seven thresholds + training/validation metadata),
`train.py`, `training-seed.json` (seed 4241372559, campaign seed 42),
`training-report.json`, `latency-local.json`, `verification.json`, `README.md`;
checkpoints in `../training-state/`.
