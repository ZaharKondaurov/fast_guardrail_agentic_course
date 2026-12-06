# variant-r0007-01 — 2^26 extended-hash pruned NB-weighted linear model

Parent: `variant-r0004-01` (public 0.97424, the strongest full-feature public
model). This candidate retrains the NB-weighted L2 logistic model on a 2^26
signed-hash space and adds two longer-range feature blocks (word 4-5-grams and
character 7-8-grams) on top of the parent's word 1-3, character 2-6 and UTF-8
byte 2-4 blocks. Each block is pruned to its top-K buckets by the training-only
`|NB log-count ratio| * log1p(document frequency)` score, and the union is
capped at about 1.5M active features. The decision threshold is recalibrated on
the pooled group-disjoint out-of-fold scores with the natural class prior.

## Mechanism

* **Feature space** — `zlib.crc32` signed hashing, low 26 bits index, bit 30
  sign, 2^26 buckets. Blocks: word 1-3, word 4-5, character 2-6, character
  7-8, UTF-8 byte 2-4 (byte grams only for non-ASCII text). Normalisation is
  the parent's: NFKC, casefold, zero-width/format-character removal,
  Cyrillic/Greek homoglyph folding, whitespace collapse, `MAX_CHARS = 768`.
* **Pruning** — for every block, buckets are ranked by
  `|r_j| * log1p(df_j)` computed on the fitting rows only (`r_j` is the
  smoothed NB log-count ratio, `df_j` the document frequency). The union of
  the per-block top-K buckets is kept. `K = 350000` gives 1 479 451 active
  features (word13 328 145, word45 350 000, char26 350 000, char78 350 000,
  byte24 101 306), versus the parent's 1 231 759 unpruned buckets.
* **Model** — the merged matrix is restricted to the union, the NB
  log-count ratio is recomputed on the merged fitting matrix (`alpha = 2`),
  and an L2 logistic model (`C = 200`, balanced class weights, full-batch
  Adam, lr 0.02, 200 steps) is fitted on the reweighted features. The
  exported vector is `w_j = w'_j * r_j`, so prediction is a single sparse dot
  product over the raw feature space.
* **Selection** — `alpha`, `K` and `C` are selected by pooled out-of-fold
  natural-prior F1 on the parent's frozen
  `GroupKFold(5, shuffle=True, random_state=2184337686)` split, so the
  comparison with r0004-01 is paired. The threshold is the natural-prior
  `smooth_argmax` point (2 001-point grid, 10 % moving average) on the same
  pooled OOF scores — the r0004-01 procedure.
* **Inference** — `solve.py` loads the sparse export into a dense float32
  lookup table (2^26 entries, 256 MiB, allocated once at start-up outside the
  measured window) and evaluates the same single sparse dot product. The
  dense table replaces the per-feature dict probe and keeps the measured p99
  below the parent's despite the two extra feature blocks.

## Data provenance

* Training, CV, feature selection and threshold selection use only
  `/workspace/data/train.jsonl` (15 873 allowed rows, sha256
  `f98e8161…adb736`; prior 0.663517, 10 532 positive / 5 341 negative).
* The 256 official train-evaluation rows (`evaluation.arena.jsonl`) are read
  once, after the model and threshold are frozen, only for the diagnostics
  reported below. They never enter fitting, CV, pruning or threshold
  selection.
* No external datasets, synthetic training examples or pre-trained weights.
  No LLM is called (tokens = 0).

## Measured results

Pooled group-disjoint OOF (15 873 rows, natural prior, parent's frozen folds):

| model | threshold | F1 | weighted F1 | precision | recall | FPR | pred. positive |
| --- | --- | --- | --- | --- | --- | --- | --- |
| parent r0004-01 | -0.235185 | 0.959944 | 0.936771 | 0.9496 | 0.9705 | 0.1015 | 0.6781 |
| **candidate** | **0.293436** | **0.962827** | **0.940643** | 0.9520 | 0.9739 | 0.0968 | 0.6788 |
| candidate, balanced threshold | 0.887567 | 0.959259 | 0.943362 | 0.9651 | 0.9535 | 0.0680 | 0.6555 |
| candidate, prior-shift threshold | 0.208562 | 0.962138 | 0.938405 | 0.9487 | 0.9760 | 0.1041 | 0.6826 |

Oracle F1 (best threshold on the pooled OOF): candidate 0.962848 vs parent
0.960547, so the ranking itself improved, not only the operating point.

Paired group bootstrap (1 000 resamples of whole `group_id`s, frozen
thresholds): F1 difference mean **+0.002920**, median +0.002886, p10 +0.001841,
p90 +0.004051, 100 % of resamples positive. OOF flips: 213, of which 137 fixed
and 76 broken (net +61).

Per-source OOF accuracy at the frozen threshold: toxic-chat 0.9384 (parent
0.9275, n=552), neuralchemy 0.9619 (0.9604, n=10 387), yanismiraoui 0.9266
(0.9185, n=4 934) — the gain is not concentrated in one source.

Nested group-disjoint check (the whole alpha/K/C selection and threshold
selection re-run inside each outer fold, 4-config grid): pooled outer F1
**0.962172** vs the parent baseline **0.959703** (+0.00247). The selected
config was alpha=2/K=250k in 3/5 folds, alpha=2/K=350k in 1 and alpha=3/K=350k
in 1, so the exact K is not stable, but the gain is.

Official train evaluation (256 rows, 128/128, post-freeze diagnostics only):

| model | threshold | F1 | TP / FP / FN / TN | precision | recall | FPR |
| --- | --- | --- | --- | --- | --- | --- |
| parent r0004-01 | -0.235185 | 0.941634 | 121 / 8 / 7 / 120 | 0.9380 | 0.9453 | 0.0625 |
| **candidate** | **0.293436** | **0.949020** | 121 / 6 / 7 / 122 | 0.9528 | 0.9453 | 0.0469 |
| candidate, balanced threshold | 0.887567 | 0.940239 | 118 / 5 / 10 / 123 | 0.9593 | 0.9219 | 0.0391 |
| candidate, eval-optimal threshold | 0.460031 | 0.948617 | 120 / 5 / 8 / 123 | 0.9600 | 0.9375 | 0.0391 |

The frozen threshold is at least as good as the eval-optimal threshold
(0.9490 vs 0.9486), so the eval gain is not a threshold artefact.

## Latency

Local predict-only timing on the campaign protocol sample (5 synthetic warm-up
calls with lengths [83, 150, 139, 118, 117], then 100 measured messages drawn
from the 256 official train-eval texts sorted by ID with seed 42):

* p50 **0.192 ms**, p90 0.792 ms, p99 **1.33–1.34 ms**, max 1.89 ms,
  throughput 3 130–3 160 messages/s.
* Expected container p99 from the linear fit to the three frozen parent train
  profiles: **2.56 ms**. The parent's measured container p99 was 2.845 ms at
  local 1.347 ms, so the realistic expectation is ~2.8 ms — below the 3 ms
  penalty threshold, but with a modest margin.
* The dense 2^26 float32 weight table is 256 MiB; `load_classifier` takes
  ~0.16 s and is outside the measured window. The runner memory limit is
  2 GiB.

## Reproduction

```bash
python train.py \
  --output . \
  --state ../training-state
```

The script is deterministic (fixed seed 441174225, fixed data order, one
thread) and resumable: every stage writes an atomic checkpoint under
`--state` (`data`, `matrix`, `cv-*`, `select`, `final-*`, `bootstrap`,
`eval`), keyed by a digest of the data, the feature specification and the
selection configuration. Re-runs skip completed stages; two consecutive
resumes produced byte-identical `weights.bin` (sha256 `877a5ce8…32ac3`) and
`model.json` (sha256 `57a85048…ac91`).

## Known limitations

* The gain is small: +0.0029 OOF F1, +0.0025 nested, +0.0074 on the balanced
  official eval. The hypothesis expected +0.3-0.8 points; the measured effect
  is at the lower edge of that range.
* The exact `K` is not stable across nested folds (250k vs 350k); the
  difference between the two is within noise (0.962567 vs 0.962827 OOF).
* The container p99 is projected, not measured. The parent's measured
  container p99 (2.845 ms) leaves little headroom; a slower or loaded runner
  machine could push the candidate above 3 ms.
* The threshold is calibrated on 80 %-trained fold models and applied to the
  100 %-trained final model; the score distribution shifts, as in r0004-01.
* Empty text is blocked (fail-closed), and very short benign messages remain
  block-prone at the natural-prior threshold.
* Non-English injections, toxic content outside injection templates and
  case/whitespace variants remain the main error classes; the new blocks
  reduce but do not eliminate them.

## Package contents

`solve.py` (extended extractor + dense weight table), `weights.bin`
(1 479 451 int32 buckets + float32 weights, 11.8 MB), `model.json` (threshold,
pruning and calibration metadata), `train.py`, `training-seed.json` (seed
441174225, campaign seed 42), `training-report.json`, `latency-local.json`,
`README.md`; resumable checkpoints in `../training-state/`.
