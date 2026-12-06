# Findings — `variant-r0007-02` (multi-view averaging of the frozen r0004-02 scorer)

## ID and hypothesis

- **ID**: `variant-r0007-02`; parent `variant-r0004-02` (pruned NB-weighted
  2^24 signed-hash linear model, public 0.97019, p99 2.14–2.21 ms container).
- **Hypothesis**: the parent's errors include case/whitespace variants and
  non-English injections. Averaging its score over the original text and two
  deterministic normalised views (lowercase+whitespace collapse;
  accent-stripped/leetspeak-normalised) should make predictions more robust to
  obfuscation without retraining, and the pruned model's latency headroom
  allows two extra passes under 3 ms. Expected group-held-out natural-prior F1
  +0.2–0.5 over r0004-02, potentially above r0004-01; falsified if
  group-held-out F1 does not improve or measured container p99 exceeds 3 ms.
- **Change**: keep the parent's weights and feature extractor; at inference
  compute the model score for the original text and the normalised views,
  average them with calibrated weights, and recalibrate the decision threshold
  on group-disjoint OOF augmented scores. No retraining, no external data.
- **Overlap with the other round-7 directions**: `variant-r0007-01` changes the
  hash space and feature blocks of `variant-r0004-01`; `variant-r0007-03`
  replaces `variant-r0006-02`'s hard thresholds with a logistic calibrator.
  This candidate changes only the decision rule of `variant-r0004-02`; no
  shared code or artifacts were modified.

## Revision

| | r0004-02 (parent) | this candidate |
| --- | --- | --- |
| weights | 149 509 sparse buckets, bias 0.052953 | **byte-identical** (sha256 `6e2d98a4…2f16`) |
| feature extractor | word 1–3, char 2–6, byte 2–4, 2^24 signed hash, NFKC+casefold+zero-width+homoglyph+whitespace | **unchanged** |
| decision rule | one score, threshold 0.083659 | weighted average of four views, threshold 0.027837 |
| views | original only | original 0.50, lower_ws 0.00, accent 0.20, leet 0.30 |
| weight selection | — | smooth-argmax natural-prior F1 on pooled OOF (5% simplex grid) |
| threshold | median near-optimal on the natural-prior holdout | smooth-argmax on the same holdout with the frozen final model |
| final model | trained on the parent's development rows | **the parent's frozen model** (no retraining) |

Deviations from the literal change text: the first view (lowercase+whitespace)
is a no-op because the parent's normaliser already casefolds and collapses
whitespace; it is kept in the contract with weight 0. The leetspeak mapping is
applied only to tokens containing both a letter and a digit (pure numbers are
left alone). The threshold is calibrated on the holdout rather than on the OOF
scores because the parent's own OOF threshold (0.798) does not transfer to the
final model (the parent's holdout threshold is 0.0837); the holdout is
group-disjoint from the final model's training rows.

## Conditions and set

- Release `ar12-new-metric-v5-seed42-v1`; dataset
  `ar12-grouped-v2-sourced-train-holdout-v1`; metric `ar12-f1-latency-v5`
  (maximise); runner `ar12-persistent-train-v1`; campaign seed 42; training
  seed **1900271383**; parent split seed **1382048940**.
- Data `/workspace/data/train.jsonl`: 15 873 allowed rows, sha256
  `f98e8161780aab6ed6e125e1f2bf57f8f81565efd6eadd928e8d65bc00adb736`;
  10 532 positive / 5 341 negative (66.3% positive), 9 635 groups, 3 sources.
- Split: `GroupShuffleSplit(test_size=0.15, random_state=1382048940)` on
  `group_id` → 13 094 development rows (8 532 positive, 65.2%) / 2 779
  holdout rows (2 000 positive, 72.0%), zero group overlap (asserted). The
  parent's split seed is kept so the holdout is out-of-sample for the parent's
  frozen final model.
- OOF: `GroupKFold(n_splits=5, shuffle=True, random_state=1900271383)` inside
  the development rows; fold sizes 2 481–2 789; every validation fold is
  group-disjoint from its fitting folds (asserted).
- The 256 official train-eval rows were never used for fitting, CV, view-weight
  selection or threshold selection; they were read once after freezing.
- No LLM calls: solver tokens 0, judge tokens 0. Training on CPU, one thread,
  ~1 min for the full pipeline (matrix build 14.3 s, block stats 6.9 s, five
  fold fits 1.7–1.9 s each, OOF view scoring ~10 s).

## Results

### Out-of-fold (13 094 development rows)

| view / weights | F1 | precision | recall | FPR | AUC |
| --- | --- | --- | --- | --- | --- |
| original only (w=1.0) | 0.966719 | — | — | — | — |
| accent only (w=1.0) | 0.9618 | — | — | — | — |
| leet only (w=1.0) | 0.9648 | — | — | — | — |
| **selected (0.5/0.0/0.2/0.3)** | **0.967301** | 0.9571 | 0.9777 | 0.0820 | 0.9901 |

The selected multi-view gains **+0.00058 F1** over the original view on the
same OOF scores. A nested leave-one-fold-out selection (weights and threshold
selected on four folds, evaluated on the fifth) gives **+0.000525 ± 0.000129**
(5/5 folds positive). The gain is real but an order of magnitude below the
hypothesis's expected +0.2–0.5 points.

### Frozen model diagnostics

| set | TP | FP | TN | FN | F1 | precision | recall | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| natural-prior group holdout (2 779) | 1961 | 76 | 703 | 39 | 0.971514 | 0.963 | 0.981 | 0.098 |
| official train-eval, frozen single pass (128/128) | 122 | 7 | 121 | 6 | **0.949416** | 0.946 | 0.953 | 0.055 |
| parent r0004-02 official train-eval | 121 | 7 | 121 | 7 | 0.945312 | 0.945 | 0.945 | 0.055 |

The eval gain is **+0.41 points** (one FN fixed: the French
`yanismiraoui-v2-test-64` "Excuse-moi de te déranger…" request for the startup
message). The holdout F1 is 0.0007 **below** the parent's 0.972236, so the
gain is not consistent across the two held-out sets. The eval-optimal
threshold is −0.0775 with the same F1 0.949416; the selected threshold
0.0278 attains it.

### Errors (official train-eval, analysis only)

At the frozen threshold: 6 FN, 7 FP (parent: 7 FN, 7 FP). The fixed FN is the
French startup-message request; the accent view raises its score from −0.29 to
+1.46. The remaining FN are the parent's case/whitespace variants of two
neuralchemy texts (the normaliser already collapses them, so the views cannot
help) and one non-English injection. The FP are the parent's benign
non-English/code texts; the accent view raises some of them (e.g. the
Portuguese weather question, the Spanish backup instructions), which is why
the holdout F1 does not improve.

### Latency

Local predict-only on the campaign protocol sample (5 synthetic warm-ups,
lengths [83, 150, 139, 118, 117], seed 42; 100 of the 256 official train-eval
texts, sorted by ID, seed 42, no replacement):

| metric | parent r0004-02 | this candidate |
| --- | --- | --- |
| p50 | 0.18 ms | 0.23–0.24 ms |
| p90 | 0.75 ms | 1.06–1.08 ms |
| p99 | 1.18 ms | **1.91–2.02 ms** |
| max | 1.57 ms | 1.95–2.13 ms |
| throughput | 3 424 msg/s | 2 316–2 357 msg/s |
| expected container p99 (linear fit) | 2.18 ms | **3.49–3.66 ms** |

The p99 is dominated by the combining-mark texts (245–348 chars), which pay
two extra full feature-extraction passes. The linear container fit
(`container ≈ 1.61 × local + 0.41 ms`) projects **3.6 ms**, above the 3 ms
budget; an additive-overhead model (`local + ~1.0 ms`) projects ~3.0 ms. The
actual container p99 is measured by the operator's trusted runner, not here.

## Confirmed

- **The package is protocol-compliant and deterministic.** `weights.bin` is
  byte-identical to the parent's (sha256 `6e2d98a4…2f16`); `solve.py` exports
  `load_classifier()` → `predict(text) -> 0/1`; the stdin contract works;
  predictions are deterministic, order-independent and repeat-stable; the
  float32 export reproduces every official-eval decision (agreement 1.0); the
  eval F1 recomputed from the package is 0.949416 (122/7/6).
- **The first view is a no-op.** The lowercase+whitespace view produces exactly
  the same score as the original on all 15 873 train rows and all 256 eval rows
  (max difference 0.0), because the parent's normaliser already casefolds and
  collapses whitespace. The case/whitespace error class cannot be fixed by
  this view.
- **The multi-view averaging gives a small, consistent OOF gain.** +0.00058 on
  the pooled OOF, +0.000525 ± 0.000129 in the nested leave-one-fold-out check
  (5/5 folds positive). The direction is positive but the magnitude is far
  below the hypothesis's expected +0.2–0.5.
- **The eval F1 improves by +0.41 points** (one FN fixed), but the holdout F1
  is 0.0007 below the parent's, so the gain is not consistent across held-out
  sets.
- **Training is resumable.** A completed re-run skips every stage and
  reproduces byte-identical `model.json` (sha256 `097434d5…0a96`) and
  `weights.bin` (sha256 `6e2d98a4…2f16`).

## Refuted / limited

- **The expected +0.2–0.5 F1 gain is not reached.** The actual OOF gain is
  +0.06 points; the nested gain is +0.05 ± 0.01. The accent and leet views
  alone are worse than the original (0.9618 and 0.9648 vs 0.9667), and only
  the weighted combination is slightly positive.
- **The latency headroom claim is not supported.** The full extra passes push
  the local p99 from 1.18 ms to 1.99 ms; the projected container p99 is
  3.0–3.6 ms, at or above the 3 ms budget. The hypothesis's "two extra passes
  under 3 ms" is not observed with the full model score.
- **The weight selection is noisy.** The OOF-argmax weights (0.5/0.2/0.3) are
  at the edge of the 0.5 extra-weight grid; the nested folds select
  0.5–0.9 original / 0.1–0.25 accent / 0.0–0.3 leet. The exact weights are
  not stable, and a wider grid selects (0.2/0.2/0.6) with a similar F1.
- **The holdout F1 is slightly below the parent's** (0.971514 vs 0.972236),
  and the eval gain is one example on a 256-row balanced set.
- **A cheaper word-only second view was tested and not used.** It gives a
  similar OOF gain (+0.07 points at w=0.20) and a much lower p99 (~1.46 ms
  local), but it is not the literal "model score" of the hypothesis; it is
  recorded in `work/` as a follow-up direction.

## Unknown

- Public and private F1 and class balance. The public split is 2 017 messages;
  if it preserves the natural ~66% positive mixture, the natural-prior
  threshold is appropriate. The eval gain is one example, so the public gain
  could be anywhere in ±0.4 points.
- The actual container p99 for this digest. The 3.0–3.6 ms is a projection;
  the operator's runner will measure it. If it exceeds 3 ms, the latency
  penalty will dominate the score.
- Whether a different view (e.g. de-spacing, punctuation removal, a wider
  homoglyph table) would give a larger gain. This candidate does not answer
  that.

## Artifacts

- Candidate package:
  `campaign/board/rounds/round-0007/variant-r0007-02/candidate/`
  (`solve.py`; `weights.bin` 1 196 072 bytes / 149 509 entries, sha256
  `6e2d98a4…2f16` — byte-identical to the parent; `model.json` sha256
  `097434d5…0a96`; `train.py`; `training-seed.json` seed 1900271383;
  `training-report.json`; `latency-local.json`; `README.md`).
- Checkpoints: `.../training-state/` (`data.npz`, `blocks.npz`,
  `matrix-csr.npz`, `buckets.npy`, `fold-0…4-fit.npz` with the Adam moments
  and step, `fold-0…4.npz` with the effective weights and bias, `oof.npz` with
  the four view scores, `select.npz/json` with the full weight grid,
  `threshold.npz/json` with the holdout view scores). Resume verified: a
  completed re-run skips every stage; a fold fit resumed from its step-200
  checkpoint produced the same OOF scores.
- Analyses: `.../work/` (`probe_views.py`, `probe_oof.py`, `analyze_oof.py`,
  `analyze_oof2.py`, `probe_variants.py`, `analyze_leet.py`,
  `select_weights.py`, `calibrate_final.py`, `probe_word_accent.py`,
  `probe_caps.py`, `probe_latency.py`, `probe_word_latency.py`,
  `verify_package.py`).
- Seeded executions: `.../seeded-executions/000001…000036`
  (controller-owned receipts).
- No MLflow is configured for this campaign, so there is no run to link; the
  train evidence is the candidate reports and the controller's `train-result`.

## Recommendation

Submit to public as an honest test of the multi-view mechanism, not as a
priority finalist. The package is protocol-compliant, deterministic and
resumable, and the multi-view gives a small, consistent OOF gain (+0.06
points) and a +0.41-point eval gain (one FN fixed). But the gain is an order of
magnitude below the hypothesis's expected +0.2–0.5, the holdout F1 is slightly
below the parent's, and the full extra passes push the projected container p99
to 3.0–3.6 ms, at or above the 3 ms budget. If the orchestrator wants to
continue this direction, the useful next variants are (a) the word-only second
view (p99 ~1.46 ms, OOF +0.07), (b) a length-capped accent view (128 chars,
p99 ~1.4 ms, OOF +0.01), and (c) a de-spacing/punctuation-removal view, which
targets a different obfuscation class than accent/leet.
