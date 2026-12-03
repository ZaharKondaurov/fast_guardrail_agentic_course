# variant-r0006-02 — script-profile × length thresholds on the r0005-01 model

Parent: `variant-r0005-01` (NB-weighted 2^24 signed-hash linear model, public
0.97455). This is a calibration-only candidate: `weights.bin` is byte-identical
to the parent (`sha256 209d6163…42ddd6`), the feature extraction and bias are
unchanged, and only the decision rule changes. The parent compares the score
with one of four thresholds selected from the length of the normalised text;
this candidate replaces that table with six thresholds selected from the script
profile (does the normalised text contain any non-ASCII character?) and the
same length buckets, shrunk toward the global threshold by cell row count.

## Mechanism

* **Frozen model** — `weights.bin` sha256 `209d6163…42ddd6`, bias
  `-0.18563423117768596`, 1 231 759 sparse weights. The feature pipeline, hash
  space, NB weighting and single sparse dot product are unchanged. The
  candidate `solve.py` normalises the text once, extracts the same features,
  and adds only `str.isascii()`, a `len()` and a table lookup.
* **Cells** — `solve.normalize(input).isascii()` × `len(normalize(input))`:
  ASCII short (1–49), ASCII medium (50–200), ASCII long (>200), non-ASCII
  short/medium/long, and `global` for empty normalised text (fallback).
* **Threshold selection** — the parent's pooled out-of-fold (OOF) scores are
  group-disjoint: the frozen weights were fitted on all 15 873 allowed rows
  with `GroupKFold(5, shuffle=True, random_state=2184337686)`, so every row is
  scored by a fold model that never saw its `group_id`. For each cell the
  threshold maximises the unweighted F1 curve after a 10 % moving-average
  smoothing over a 2 001-point grid spanning that cell's OOF score range —
  exactly the parent's `smooth_argmax` rule. The selected threshold is then
  shrunk toward the global threshold: `t = w·t_opt + (1−w)·t_global` with
  `w = n_cell / (n_cell + 250)`. `k = 250` is a fixed prior worth about one
  smallest-cell of observations (the smallest cell has 304 rows); it was not
  tuned on the evaluated metric. The global threshold is the same procedure on
  all rows and reproduces the parent's `-0.23518484386186067` exactly.
* **Freeze then report** — `model.json` was written before the 256 official
  evaluation rows were read. Those rows never entered fitting, CV, threshold
  selection or any other decision.

## Data provenance

* Calibration uses only `/workspace/data/train.jsonl` (15 873 allowed rows,
  sha256 `f98e8161…adb736`) and the frozen weights' stored OOF scores
  (`round-0003/variant-r0003-01/training-state/cv-nb-a3-C50-*.npz`), which were
  cross-checked against `round-0004/variant-r0004-01/training-state/oof.npz`
  (exact match, max abs diff 0.0).
* The 256 official train-evaluation rows (`evaluation.arena.jsonl`) are used
  once, post-freeze, only for the diagnostics reported below.
* No external datasets, synthetic examples or pre-trained weights. No LLM is
  called (tokens = 0).

## Measured results

Thresholds selected on the pooled OOF (natural prior 0.663517):

| cell | condition | n | positives | optimum | weight | **threshold** |
| --- | --- | --- | --- | --- | --- | --- |
| ascii_short | ASCII, 1–49 | 3 741 | 1 556 | -0.4646 | 0.937 | **-0.450272** |
| ascii_medium | ASCII, 50–200 | 6 244 | 4 468 | -0.2788 | 0.962 | **-0.277115** |
| ascii_long | ASCII, >200 | 1 570 | 1 390 | -0.1911 | 0.863 | **-0.197122** |
| nonascii_short | non-ASCII, 1–49 | 304 | 276 | -0.6138 | 0.549 | **-0.442965** |
| nonascii_medium | non-ASCII, 50–200 | 3 045 | 2 148 | -0.0167 | 0.924 | **-0.033287** |
| nonascii_long | non-ASCII, >200 | 969 | 694 | -0.1912 | 0.795 | **-0.200253** |
| global (fallback) | empty | 0 | 0 | — | — | **-0.235185** |

Pooled group-disjoint OOF (15 873 rows, natural prior):

| rule | F1 | weighted F1 | precision | recall | FPR | pred. positive |
| --- | --- | --- | --- | --- | --- | --- |
| parent global threshold | 0.959944 | 0.936771 | 0.9496 | 0.9705 | 0.1015 | 0.6781 |
| parent length rule (r0005-01) | 0.960542 | 0.938283 | 0.9516 | 0.9696 | 0.0972 | 0.6761 |
| **cell rule (candidate)** | **0.960583** | 0.937885 | 0.9507 | 0.9707 | 0.0992 | 0.6774 |

The cell rule changes 68 OOF decisions relative to the parent length rule:
45 ASCII-medium rows flip pass→block (24 negatives, 21 positives), 19
non-ASCII-medium rows flip block→pass (11 negatives, 8 positives), 3 ASCII-short
rows flip block→pass (1 negative, 2 positives) and 1 non-ASCII-short row flips
block→pass (a negative). Net: +11 TP, +11 FP, −11 FN, −11 TN — accuracy is
unchanged and F1 improves by only +0.000041.

Per-cell OOF (cell rule vs parent length rule):

| cell | F1 cell | F1 parent | TP/FP/FN cell | TP/FP/FN parent |
| --- | --- | --- | --- | --- |
| ascii_short | 0.965364 | **0.965714** | 1519/72/37 | 1521/73/35 |
| ascii_medium | 0.964306 | **0.964461** | 4336/189/132 | 4315/165/153 |
| ascii_long | **0.949011** | **0.949011** | 1368/125/22 | 1368/125/22 |
| nonascii_short | **0.982014** | 0.980251 | 273/7/3 | 273/8/3 |
| nonascii_medium | **0.956159** | 0.955658 | 2061/102/87 | 2069/113/79 |
| nonascii_long | **0.954839** | **0.954839** | 666/35/28 | 666/35/28 |

Nested 5-fold check (all thresholds re-selected on four folds, applied to the
fifth):

| rule | pooled F1 |
| --- | --- |
| nested global | 0.959703 |
| nested length (r0005-01 rule, re-selected) | **0.959951** |
| nested cell rule | 0.959921 |
| parent frozen length thresholds | 0.960542 |

Paired per-fold difference cell − nested length: mean +0.0000026, SE 0.0002104,
wins 2/5. The cell rule is a tie with the parent's length rule, not an
improvement. The gap between the nested and frozen rules (−0.00059) is the
threshold-selection noise shared by both rules.

Paired group bootstrap (1 000 resamples of whole `group_id`s, fixed frozen
thresholds): cell − parent length mean +0.000051, median +0.000059, p10
-0.000550, p90 +0.000641, fraction positive 0.554. Cell − global mean
+0.000644, fraction positive 0.921 — the same gain r0005-01 already had over
the global threshold. Per-cell threshold stability (1 000 resamples, 401-point
grid): ascii_short median -0.483 (p10 -0.781, p90 -0.242), ascii_medium median
-0.280 (p10 -0.378, p90 -0.006), nonascii_short median -0.417 (p10 -0.670,
p90 -0.207), nonascii_medium median -0.044 (p10 -0.122, p90 +0.033).

Official train evaluation (256 rows, 128/128, post-freeze diagnostics only):

| rule | F1 | TP / FP / FN / TN | precision | recall | FPR |
| --- | --- | --- | --- | --- | --- |
| parent global threshold | 0.941634 | 121 / 8 / 7 / 120 | 0.9380 | 0.9453 | 0.0625 |
| parent length rule | 0.941634 | 121 / 8 / 7 / 120 | 0.9380 | 0.9453 | 0.0625 |
| **cell rule (candidate)** | **0.945313** | 121 / 7 / 7 / 121 | 0.9453 | 0.9453 | 0.0547 |

Exactly one eval row flips: a benign non-ASCII medium message whose score lies
between the parent's medium threshold (-0.1207) and the non-ASCII-medium
threshold (-0.0333) now passes (FP 8 → 7). No true positive is lost. This is a
genuine but single-row (+0.0037 F1) effect on a 256-row balanced set.

Per-source OOF accuracy: toxic-chat 0.9384 vs 0.9330 (+0.0054, n=552),
neuralchemy 0.9605 vs 0.9598 (+0.0008, n=10 387), yanismiraoui 0.9199 vs 0.9222
(−0.0022, n=4 934). The split helps the small toxic slice and neuralchemy but
slightly hurts the main non-English source, contrary to the hypothesis.

## Latency

`weights.bin` and the feature extraction are byte-identical to the parent; the
only added work is one `str.isascii()` call and a table lookup. Local
predict-only probe (5 warm-up calls, 100 measured calls on a seed-42 sample of
the 256 eval texts, parent and candidate on the same sample, three alternating
runs): candidate p50 0.279 ms, p99 2.132 ms, max 2.198 ms, 2 220 msg/s; parent
p50 0.274 ms, p99 2.137 ms, max 2.207 ms, 2 271 msg/s. The difference is noise.
The operator's container profile is not measured here; because the code path is
the parent's plus a comparison, the expected container p99 is the parent's
profile.

## Reproduction

```bash
python train.py \
  --parent ../parents/variant-r0005-01 \
  --parent-state ../../../round-0003/variant-r0003-01/training-state \
  --parent-oof ../../../round-0004/variant-r0004-01/training-state/oof.npz \
  --output . --state ../training-state
```

The script is deterministic (seed 1506704050, campaign seed 42, fixed data
order, one thread) and resumable: every stage writes an atomic checkpoint under
`--state` (`frozen-weights`, `oof`, `thresholds`, `holdout`, `nested`,
`bootstrap`, `freeze`, `eval`), keyed by a digest of the data, the frozen
weights, the candidate `solve.py` and the calibration configuration. Re-runs
skip completed stages; a run interrupted after `bootstrap` and resumed
reproduces byte-identical `model.json` and `training-report.json`. There is no
optimizer/scheduler state to checkpoint because the model is frozen;
`frozen-weights.bin` in the state directory is the byte-identical parent export.

## Verification

* `weights.bin` sha256 `209d6163…42ddd6` is byte-identical to the parent.
* Candidate and parent normalisation and feature extraction produce exactly the
  same strings and feature counts on all 15 873 train and all 256 eval texts
  (0 mismatches); the scores are bit-identical (max abs diff 0.0).
* `predict()` implements `score >= cell_threshold` exactly on all eval texts
  and on a 300-row train sample (0 mismatches); predictions are deterministic
  and independent of call order.
* The `__main__` stdin/stdout block returns `{"answer": "..."}` for a task
  passed on stdin.
* The recomputed global threshold reproduces the parent's
  `-0.23518484386186067` exactly.

## Known limitations

* **The stated mechanism is largely refuted.** The hypothesis expected a lower
  threshold for non-ASCII injections and a higher one for ASCII code-like
  benign text. The selected non-ASCII *medium* threshold is much higher (more
  conservative), the ASCII *medium* threshold is lower (more aggressive), and
  the net OOF effect is +0.000041 F1 — two orders of magnitude below the
  expected effect and statistically indistinguishable from zero (bootstrap
  fraction positive 0.554, p10 −0.00055). The nested comparison against the
  parent's length rule is a tie (+0.0000026, SE 0.00021, 2/5 folds).
* **The script flag is weak.** 4 318 of 15 873 rows contain a non-ASCII
  character in the normalised text, but 82 % of those have a non-ASCII ratio
  below 5 % (median 2.4 %, p90 6.8 %, p99 43.5 %). The binary flag mostly
  reacts to a single accent or typographic character; French/Spanish text
  typed without accents is ASCII, while an English message with a curly quote
  or emoji is non-ASCII. 886 rows change flag between the raw and the
  normalised text because homoglyph folding removes non-ASCII characters.
* **The one clear win is a single eval row**: F1 0.941634 → 0.945313 on the
  official 256-row evaluation (one benign non-ASCII medium false positive
  removed). The 256-row set has a ±~0.01 F1 standard error, so this is not
  evidence of a public gain.
* The weighted (class-balanced) OOF F1 falls slightly, 0.938283 → 0.937885; the
  cell rule trades a little precision for recall in the non-ASCII cells.
* The public class ratio is unknown. The thresholds were selected under the
  natural train prior (0.6635); if public is 50/50 the effect may shrink or
  change sign. The public score is the decisive test: the hypothesis is
  falsified if it drops below 0.97455.
* Container p99 is not measured locally; the local probe is not the operator's
  profile.
* The OOF scores come from 80 %-trained fold models while inference uses the
  100 %-trained frozen weights; the score distribution is shifted, which is why
  the thresholds are applied to the final model as-is (the same caveat as the
  parent).

## Package contents

`solve.py` (script × length threshold lookup; feature extraction identical to
the parent), `weights.bin` (parent byte-identical), `model.json` (seven
thresholds + calibration/validation blocks; the inherited `validation.cv` table
and the top-level `calibration` block describe the frozen weights' training and
the parent's global-threshold calibration, not the deployed decision rule),
`train.py` (calibration script), `training-seed.json` (seed 1506704050,
campaign seed 42, weights training seed 2184337686), `training-report.json`,
`latency-local.json`, `README.md`; checkpoints in `../training-state/`.