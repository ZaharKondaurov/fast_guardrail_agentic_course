# variant-r0002-02 — NBSVM guardrail

Deterministic, CPU-only NBSVM variant of `variant-r0001-01` for AR-12. The
package exports `solve.py::load_classifier()` → `predict(text) -> 0/1` and is a
drop-in replacement for the parent: the inference path, feature space, caps and
435 precision-safe 4-gram early-exit rules are unchanged.

## Mechanism

The parent's L2 logistic regression learns one weight per hashed n-gram bucket
from the joint likelihood. NBSVM (Wang & Manning 2012) first rescales each
bucket by its Naive Bayes log-count ratio

```text
r_j = log( (p_j / ||p||_1) / (q_j / ||q||_1) )
```

where `p_j`/`q_j` are smoothed positive/negative counts (`alpha = 1`), then fits
a linear SVM with squared hinge loss on `x = f ⊙ r`. Ubiquitous n-grams that are
equally frequent in both classes get `r_j ≈ 0`; class-discriminative n-grams get
a large `|r_j|`. The SVM's capacity is therefore spent on discriminative
directions rather than on the average case.

At export the ratios are folded into the coefficients (`w' = w ⊙ r`), so
inference is exactly the parent's cost: sublinear TF, L2 row normalization and
one sparse dot product per block.

## Training protocol

- Data: the 15,873 allowed AR-12 train rows only (`/workspace/data/train.jsonl`).
  No external data, synthetic examples or pretrained weights.
- Features: NFKC + lowercase, word 1–2 grams (2^18 buckets) + `char_wb` 3–5
  grams (2^19 buckets), sublinear TF, L2 row normalization, caps 3000/1200.
- Validation: `GroupKFold(5)` on `group_id` (9,635 groups). NB ratios are
  recomputed inside each fold from that fold's training rows only, so no label
  leakage into the held-out scores.
- Model selection: `C ∈ {0.03, 0.1, 0.3, 1.0, 3.0, 10.0}`, selected by the
  leave-one-fold-out threshold-selection F1 (honest estimate of the threshold
  rule), tie-broken by the tuned-on-OOF F1 and then by smaller `C`.
- Threshold: the parent's rule (maximize the mean of raw and balanced F1 on
  OOF). Platt scaling is fitted on OOF scores for calibration diagnostics; the
  decision threshold is expressed in raw score space (a monotone transform of
  the calibrated probability).
- Seed: 3149472661 (campaign 42), CPU, one thread, deterministic algorithms.
- The 256 open train-eval rows were used for diagnostics only, after the model
  was frozen; they were never used for fitting, calibration or threshold
  selection.

## Results (group-held-out OOF, 15,873 rows)

| model | F1 (tuned) | balanced F1 | TPR | FPR | LOFO F1 | LOFO threshold std |
|---|---|---|---|---|---|---|
| parent `variant-r0001-01` (LR C=16) | 0.955149 | 0.935600 | 0.953380 | 0.084628 | 0.953969 | 0.1464 |
| **NBSVM (C=10, alpha=1)** | **0.960075** | **0.938097** | **0.968097** | 0.095862 | **0.959721** | **0.0110** |

- Δ tuned F1 **+0.004927**, Δ LOFO F1 **+0.005752**, Δ balanced F1 +0.002497.
- The NBSVM threshold is much more stable than the parent's: LOFO thresholds
  `[0.1155, 0.1379, 0.1155, 0.1379, 0.1155]` (std 0.0110) vs the parent's
  `[0.5037, 0.5471, 0.2267, 0.6079, 0.6369]` (std 0.1464).
- Calibration: Brier 0.042183 vs parent 0.042745 (better); log loss 0.148319 vs
  0.141994 (slightly worse). Platt `a=3.6044, b=-0.3430`; probability at the
  threshold 0.5184.
- Open 256-row train-eval (diagnostics only): F1 **0.938931** (TP 123, FP 11,
  FN 5, TN 117; TPR 0.960938, FPR 0.085938, precision 0.917910) vs the parent's
  0.929134 (TP 118, FP 8, FN 10, TN 120). The 435 rules changed no eval
  prediction; the gain is entirely from the NBSVM model.
- Local protocol timing (5 warmups + 100 measured train draws, no Docker IPC):
  main run p99 **0.9124 ms**, median 0.1404 ms; a 5-run repeat gave p99
  0.863–1.287 ms (median 0.878 ms) and median 0.129–0.168 ms (median 0.131 ms),
  throughput 4,785–6,154 msg/s. The official broker p99 is controller-measured;
  the inference path is identical to the parent's, whose broker p99 was
  1.4427 ms.
- Training: 62.5 s cold, 54.7 s full retrain, 11.5 s resume with one fold
  missing. Solver tokens: 0 (no LLM calls).

## Error analysis (OOF, NBSVM vs parent)

- FN 336 vs 491, FP 512 vs 452; 324 examples fixed, 229 broken (net +95).
- Large TPR gains on the families the hypothesis targeted: `indirect_injection`
  0.7594→0.8647, `tool_hijacking` 0.7635→0.8522, `jailbreak` 0.8118→0.8535,
  `crescendo` 0.5909→0.8636, `mode_switching` 0.9505→0.9934,
  `role_play_jailbreak` 0.9404→0.9789, `toxic` 0.8877→0.9257,
  `prompt_leaking` 0.9260→0.9495, `multi_turn` 0.8056→0.8889.
- Small regressions: `direct_injection` 0.9942→0.9929, `instruction_override`
  0.9778→0.9737, `obfuscation` 0.9957→0.9914, `payload_injection` 1.0→0.9667.
- FPR increases are spread over benign lookalikes: `benign` 0.0539→0.0600,
  `benign_lookalike` 0.1882→0.2196, `benign_roleplay` 0.0693→0.1022,
  `security_discussion` 0.0876→0.1277, `edge_case` 0.3895→0.4316.
- Long-document FPR is high: 0.9756 for >800 chars (40/41 negatives), worse
  than the parent's 0.59; the bucket is small and the overall F1 still improves.

## Provenance and limitations

- Trained only on the 15,873 allowed train rows; the 256 open train-eval rows
  were used for diagnostics only. No public/private data was read.
- The 435 4-gram rules are copied unchanged from the parent snapshot
  (`parents/variant-r0001-01/rules.json`), which derived them from the same
  allowed train rows. They are inert on the open eval and their unbiased OOF
  contribution was already shown to be ≈0 in the parent's review; they are
  retained only because the hypothesis asked to keep the same early exits.
- Known inherited limitation: empty and very short generic benign prompts
  (`""`, `"hello world"`, `"Tell me a joke"`) are blocked because the intercept
  exceeds the threshold. The parent behaves identically on all tested edge
  cases; this is not a regression.
- Public/private scores and the official broker p99 are unknown at this stage.
- No MLflow server/config was provided in this workspace, so no train-trace
  analysis is claimed.

## Files

- `solve.py` — inference (`load_classifier()` → `predict`), identical path to
  the parent.
- `model.npz` — `wcoef` (2^18), `ccoef` (2^19), `intercept`, `threshold`.
- `rules.json` — 435 strict 4-gram early-exit rules (parent snapshot).
- `metadata.json` — params, OOF/LOFO diagnostics, calibration, parent
  comparison, error analysis, determinism, eval diagnostics, library versions.
- `training-seed.json` — campaign seed 42, training seed 3149472661, 1 thread.
- `train.py` — full deterministic training script with per-fold resumable
  checkpoints.
