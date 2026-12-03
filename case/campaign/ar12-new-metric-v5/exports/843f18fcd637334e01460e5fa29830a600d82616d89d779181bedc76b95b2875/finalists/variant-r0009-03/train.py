"""Train the AR-12 NB-weighted sparse hashed linear classifier with feature dropout.

Candidate variant-r0009-03 (parents variant-r0004-01 and variant-r0006-02).

Mechanism
---------
* The feature extractor, normalisation, 2^24 signed-hash space, NB
  log-count-ratio weighting (alpha=3) and L2 logistic objective are those of
  variant-r0004-01 (which inherits variant-r0003-01's trained weights).
* The only training change is **feature dropout**: for every training example
  and every Adam step, each active (NB-reweighted) feature is kept with
  probability ``1 - p`` and scaled by ``1 / (1 - p)``, otherwise zeroed.  This
  is inverted feature dropout, so the expected linear predictor is unchanged;
  inference is untouched (no dropout at predict time).
* Dropout rates 0.1 and 0.2 are compared on the parent's frozen 5-fold
  ``GroupKFold(seed=2184337686)`` out-of-fold scores.  Inside each dropout
  rate, ``C`` is selected with the parent's criterion (pooled OOF
  class-balanced F1); the dropout rate is selected by pooled OOF
  natural-prior F1 at the ``smooth_argmax`` threshold (the variant-r0004-01
  criterion).
* The final model is refitted on all 15 873 allowed rows with the selected
  dropout rate and ``C``.
* The decision rule is then recalibrated with variant-r0006-02's
  script-profile x length thresholds (six cells + global fallback, shrunk
  toward the global threshold with ``k = 250``).

Only ``/workspace/data/train.jsonl`` (15 873 allowed rows) is used for
fitting, CV and calibration.  The 256 official train-evaluation rows are read
once, after the model and thresholds are frozen, only for diagnostics.

Every stage is checkpointed under ``--state`` and skipped on resume; the final
Adam fit checkpoints weights, optimizer moments, progress and the RNG state
every 20 steps.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from array import array
from pathlib import Path

# one thread, deterministic CPU execution
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.model_selection import GroupKFold

if __package__:
    from .solve import DIMENSION, MAX_CHARS, feature_counts, normalize
else:
    from solve import DIMENSION, MAX_CHARS, feature_counts, normalize

SEED = 4241372559
CAMPAIGN_SEED = 42
PARENT_SPLIT_SEED = 2184337686
N_FOLDS = 5
ALPHA = 3.0
C_GRID = (10.0, 20.0, 30.0, 50.0, 100.0)
DROPOUT_GRID = (0.1, 0.2)
BASELINE_C = 50.0
LR = 0.02
STEPS = 200
CHECKPOINT_EVERY = 20
GRID_POINTS = 2001
SMOOTH_FRACTION = 0.10
SHORT_MAX = 49
MEDIUM_MAX = 200
SHRINK_K = 250.0
THRESHOLD_GRID = 241
THRESHOLD_EPS = 0.001
LATENCY_WARMUP = 5
LATENCY_SAMPLES = 100
LATENCY_SEED = 42
# container p99 anchors: (local p99 ms, measured container p99 ms) for the
# three frozen parent packages, used only to report an expected container p99.
CONTAINER_ANCHORS = ((0.338, 1.120388), (0.362, 0.825705), (1.42, 2.704955))
BUCKET_NAMES = ("global", "ascii_short", "ascii_medium", "ascii_long",
                "nonascii_short", "nonascii_medium", "nonascii_long")


# --------------------------------------------------------------------------- io

def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: dict) -> None:
    atomic_write_bytes(path, (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def atomic_savez(path: Path, **arrays) -> None:
    tmp = path.with_name("." + path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def atomic_save_npz(path: Path, matrix) -> None:
    tmp = path.with_name("." + path.name + ".tmp.npz")
    sp.save_npz(tmp, matrix)
    os.replace(tmp, path)


def load_checkpoint(state: Path, name: str, digest: str):
    meta_path = state / f"{name}.json"
    data_path = state / f"{name}.npz"
    if not meta_path.exists() or not data_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if meta.get("config_digest") != digest:
        return None
    try:
        with np.load(data_path) as archive:
            arrays = {key: archive[key] for key in archive.files}
    except (OSError, ValueError):
        return None
    return arrays, meta


def save_checkpoint(state: Path, name: str, digest: str, arrays: dict, meta: dict) -> None:
    payload = dict(meta)
    payload["config_digest"] = digest
    payload["saved_at_ns"] = time.time_ns()
    atomic_savez(state / f"{name}.npz", **arrays)
    atomic_write_json(state / f"{name}.json", payload)


def _rng_state(seed) -> dict:
    generator = np.random.default_rng(seed)
    return json.loads(json.dumps(generator.bit_generator.state, default=int))


# ------------------------------------------------------------------- features

def build_matrix(texts: list[str]) -> tuple[sp.csr_matrix, np.ndarray]:
    """Hash every message into a compact CSR row and return the bucket map."""
    vocab: dict[int, int] = {}
    indices = array("i")
    data = array("d")
    indptr = array("q", [0])
    for text in texts:
        counts = feature_counts(text)
        for bucket, count in counts.items():
            if count == 0:
                continue
            column = vocab.get(bucket)
            if column is None:
                column = len(vocab)
                vocab[bucket] = column
            indices.append(column)
            data.append(math.copysign(1.0 + math.log(abs(count)), count))
        indptr.append(len(indices))
    matrix = sp.csr_matrix(
        (np.frombuffer(data, dtype=np.float64), np.frombuffer(indices, dtype=np.int32),
         np.frombuffer(indptr, dtype=np.int64)),
        shape=(len(texts), len(vocab)),
    )
    sp_normalize(matrix)
    buckets = np.empty(len(vocab), dtype=np.int32)
    for bucket, column in vocab.items():
        buckets[column] = bucket
    return matrix, buckets


def sp_normalize(matrix: sp.csr_matrix) -> None:
    """In-place L2 row normalisation."""
    squared = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
    norms = np.sqrt(squared)
    norms[norms == 0.0] = 1.0
    matrix.data /= np.repeat(norms, np.diff(matrix.indptr))


def nb_ratio(X: sp.csr_matrix, y: np.ndarray, alpha: float) -> np.ndarray:
    """Smoothed positive/negative log-count ratio on binarised presence."""
    Xb = X.copy()
    Xb.data = np.ones_like(Xb.data)
    pos = np.asarray(Xb[y == 1].sum(axis=0)).ravel()
    neg = np.asarray(Xb[y == 0].sum(axis=0)).ravel()
    present = (pos > 0) | (neg > 0)
    p = pos + alpha
    q = neg + alpha
    r = np.log((p / p.sum()) / (q / q.sum()))
    if present.any():
        r -= float(r[present].mean())
    r[~present] = 0.0
    return r


def reweight(X: sp.csr_matrix, r: np.ndarray) -> sp.csr_matrix:
    """Column-wise scaling of a CSR matrix by the dense vector ``r``."""
    Y = X.copy()
    Y.data = Y.data * r[Y.indices]
    return Y


# -------------------------------------------------------------------- metrics

def class_weights(y: np.ndarray) -> np.ndarray:
    return np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum())


def balanced_fit_weights(y: np.ndarray) -> np.ndarray:
    n = len(y)
    return np.where(y == 1, n / (2 * (y == 1).sum()), n / (2 * (y == 0).sum()))


def weighted_f1(y: np.ndarray, scores: np.ndarray, threshold: float, weights: np.ndarray) -> float:
    predicted = scores >= threshold
    tp = float(np.sum(weights * (predicted & (y == 1))))
    fp = float(np.sum(weights * (predicted & (y == 0))))
    fn = float(np.sum(weights * (~predicted & (y == 1))))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def select_threshold(y: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Median of the near-optimal thresholds (the parent's C-selection rule)."""
    grid = np.quantile(scores, np.linspace(0.02, 0.98, THRESHOLD_GRID))
    values = [weighted_f1(y, scores, float(t), weights) for t in grid]
    best = max(values)
    near = [float(t) for t, v in zip(grid, values) if v >= best - THRESHOLD_EPS]
    return float(np.median(near)), float(best)


def f1_curve(y: np.ndarray, scores: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Vectorised unweighted F1 for every threshold in ``grid``."""
    predicted = scores[None, :] >= grid[:, None]
    positive = y == 1
    tp = np.sum(predicted & positive[None, :], axis=1)
    fp = np.sum(predicted & ~positive[None, :], axis=1)
    npos = int(positive.sum())
    denom = tp + fp + npos
    return np.where(denom > 0, 2.0 * tp / denom, 0.0)


def smooth_argmax(y: np.ndarray, scores: np.ndarray, grid_points: int = GRID_POINTS,
                  fraction: float = SMOOTH_FRACTION) -> tuple[float, float]:
    """Natural-prior F1 threshold: 10 % moving average, argmax (r0004-01 rule)."""
    grid = np.linspace(float(scores.min()), float(scores.max()), grid_points)
    values = f1_curve(y, scores, grid)
    width = max(3, int(len(grid) * fraction) | 1)
    smooth = np.convolve(values, np.ones(width) / width, mode="same")
    index = int(np.argmax(smooth))
    return float(grid[index]), float(values[index])


def diagnostics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    tn = int(np.sum(~predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "f1": f1, "precision": precision, "recall": recall,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "predicted_positive_rate": float(predicted.mean()) if len(predicted) else 0.0,
        "n": int(len(predicted)),
    }


def diagnostics_bool(y: np.ndarray, predicted: np.ndarray) -> dict:
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    tn = int(np.sum(~predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "f1": f1, "precision": precision, "recall": recall,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "predicted_positive_rate": float(predicted.mean()) if len(predicted) else 0.0,
        "n": int(len(predicted)),
    }


# ---------------------------------------------------------------------- cells

def cell_codes(lengths: np.ndarray, is_ascii: np.ndarray) -> np.ndarray:
    """0 = global (empty), 1-3 = ASCII short/medium/long, 4-6 = non-ASCII."""
    codes = np.full(len(lengths), 6, dtype=np.int8)
    codes[lengths <= MEDIUM_MAX] = 5
    codes[lengths <= SHORT_MAX] = 4
    codes[is_ascii] = 3
    codes[is_ascii & (lengths <= MEDIUM_MAX)] = 2
    codes[is_ascii & (lengths <= SHORT_MAX)] = 1
    codes[lengths == 0] = 0
    return codes


def threshold_array(thresholds: dict) -> np.ndarray:
    return np.array([thresholds[name] for name in BUCKET_NAMES], dtype=np.float64)


def rule_predictions(scores: np.ndarray, codes: np.ndarray, thresholds: dict) -> np.ndarray:
    return scores >= threshold_array(thresholds)[codes]


def select_thresholds(y: np.ndarray, scores: np.ndarray, codes: np.ndarray,
                      mask: np.ndarray, shrink_k: float = SHRINK_K,
                      grid_points: int = GRID_POINTS,
                      fraction: float = SMOOTH_FRACTION) -> tuple[dict, dict]:
    """Select the global and per-cell thresholds on the rows in ``mask``."""
    ys, ss, cs = y[mask], scores[mask], codes[mask]
    if len(ys) == 0:
        raise ValueError("empty threshold-selection set")
    t_global, curve_global = smooth_argmax(ys, ss, grid_points=grid_points, fraction=fraction)
    thresholds = {"global": t_global}
    details = {
        "global": {"threshold": t_global, "curve_max": curve_global,
                   "n": int(len(ys)), "positives": int(ys.sum())},
    }
    for name, code in zip(BUCKET_NAMES[1:], (1, 2, 3, 4, 5, 6)):
        cell_mask = cs == code
        n_cell = int(cell_mask.sum())
        n_pos = int(ys[cell_mask].sum()) if n_cell else 0
        if n_cell < 10 or n_pos == 0 or n_pos == n_cell:
            thresholds[name] = t_global
            details[name] = {"threshold": t_global, "fallback": "global",
                             "n": n_cell, "positives": n_pos, "weight": 0.0}
            continue
        t_opt, curve_cell = smooth_argmax(ys[cell_mask], ss[cell_mask],
                                          grid_points=grid_points, fraction=fraction)
        weight = n_cell / (n_cell + shrink_k) if shrink_k > 0 else 1.0
        t_cell = weight * t_opt + (1.0 - weight) * t_global
        thresholds[name] = t_cell
        details[name] = {"threshold": t_cell, "optimum": t_opt, "curve_max": curve_cell,
                         "shrink_weight": weight, "shrink_k": shrink_k,
                         "n": n_cell, "positives": n_pos}
    return thresholds, details


# ---------------------------------------------------------------------- adam

def adam_fit_dropout(X: sp.csr_matrix, y: np.ndarray, sample_weight: np.ndarray,
                     C: float, p: float, seed, steps: int = STEPS, lr: float = LR,
                     state: Path | None = None, name: str | None = None,
                     digest: str | None = None):
    """Full-batch Adam on the L2 logistic objective with inverted feature dropout.

    ``X`` is the NB-reweighted CSR matrix.  At every step each active entry is
    kept with probability ``1 - p`` and scaled by ``1 / (1 - p)``, otherwise
    zeroed.  The mask is drawn from a seeded generator; the final fit
    checkpoints the generator state so an interrupted run resumes exactly.
    """
    n, dimension = X.shape
    resumed = load_checkpoint(state, name, digest) if state is not None else None
    if resumed is not None:
        arrays, meta = resumed
        w = arrays["w"].astype(np.float64)
        m = arrays["m"].astype(np.float64)
        v = arrays["v"].astype(np.float64)
        b = float(meta["b"])
        mb = float(meta["mb"])
        vb = float(meta["vb"])
        start = int(meta["t"])
        rng = np.random.default_rng(seed)
        rng.bit_generator.state = meta["rng_state"]
        print(f"[{name}] resumed at step {start}/{steps}", flush=True)
    else:
        w = np.zeros(dimension, dtype=np.float64)
        m = np.zeros(dimension, dtype=np.float64)
        v = np.zeros(dimension, dtype=np.float64)
        b = mb = vb = 0.0
        start = 0
        rng = np.random.default_rng(seed)
        if state is not None:
            print(f"[{name}] starting from step 0/{steps}", flush=True)

    base = X.data.copy()
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    yf = y.astype(np.float64)
    for step in range(start + 1, steps + 1):
        if p > 0.0:
            keep = rng.random(X.nnz) >= p
            X.data[:] = base * (keep / (1.0 - p))
        z = X @ w + b
        pr = 1.0 / (1.0 + np.exp(-z))
        residual = sample_weight * (pr - yf) * C
        grad_w = w + X.T @ residual
        grad_b = float(residual.sum())
        m = beta1 * m + (1 - beta1) * grad_w
        v = beta2 * v + (1 - beta2) * (grad_w * grad_w)
        mb = beta1 * mb + (1 - beta1) * grad_b
        vb = beta2 * vb + (1 - beta2) * grad_b * grad_b
        w -= lr * (m / (1 - beta1 ** step)) / (np.sqrt(v / (1 - beta2 ** step)) + eps)
        b -= lr * (mb / (1 - beta1 ** step)) / (math.sqrt(vb / (1 - beta2 ** step)) + eps)
        if state is not None and (step % CHECKPOINT_EVERY == 0 or step == steps):
            save_checkpoint(state, name, digest, {"w": w, "m": m, "v": v},
                            {"b": b, "mb": mb, "vb": vb, "t": step, "C": C, "p": p,
                             "rng_state": json.loads(json.dumps(rng.bit_generator.state, default=int))})
    X.data[:] = base
    return w, b


# ---------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("/workspace/data/train.jsonl"))
    parser.add_argument("--eval", type=Path, default=Path("/workspace/data/evaluation.arena.jsonl"))
    parser.add_argument("--parent", type=Path, required=True,
                        help="parent candidate directory (model.json, weights.bin, solve.py)")
    parser.add_argument("--parent-state", type=Path, required=True,
                        help="parent training-state directory (data.npz, cv-nb-a3-C50-*.npz)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.state.mkdir(parents=True, exist_ok=True)

    data_bytes = args.train.read_bytes()
    data_digest = hashlib.sha256(data_bytes).hexdigest()
    parent_meta = json.loads((args.parent / "model.json").read_text(encoding="utf-8"))
    parent_threshold = float(parent_meta["threshold"])
    parent_weights = int(parent_meta["weights"])
    parent_bias = float(parent_meta["bias"])
    parent_weights_digest = hashlib.sha256((args.parent / "weights.bin").read_bytes()).hexdigest()

    config = {
        "candidate": "variant-r0009-03",
        "parents": ["variant-r0004-01", "variant-r0006-02"],
        "seed": SEED, "campaign_seed": CAMPAIGN_SEED,
        "parent_split_seed": PARENT_SPLIT_SEED,
        "alpha": ALPHA, "c_grid": list(C_GRID), "dropout_grid": list(DROPOUT_GRID),
        "baseline_c": BASELINE_C, "n_folds": N_FOLDS,
        "lr": LR, "steps": STEPS, "checkpoint_every": CHECKPOINT_EVERY,
        "grid_points": GRID_POINTS, "smooth_fraction": SMOOTH_FRACTION,
        "short_max": SHORT_MAX, "medium_max": MEDIUM_MAX, "shrink_k": SHRINK_K,
        "threshold_grid": THRESHOLD_GRID, "threshold_eps": THRESHOLD_EPS,
        "dimension": DIMENSION, "max_chars": MAX_CHARS,
        "data_sha256": data_digest,
        "parent_weights_sha256": parent_weights_digest,
        "dropout": "inverted feature dropout on NB-reweighted active entries, resampled every Adam step",
    }
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    print("config digest", digest, flush=True)
    print("data sha256", data_digest, "parent weights sha256", parent_weights_digest, flush=True)

    # ---- stage 1: data + group-disjoint folds + normalised text statistics
    checkpoint = load_checkpoint(args.state, "data", digest)
    if checkpoint is not None:
        fold_id = checkpoint[0]["fold_id"]
        y = checkpoint[0]["y"]
        norm_lengths = checkpoint[0]["norm_lengths"]
        norm_is_ascii = checkpoint[0]["norm_is_ascii"]
        print(f"[data] resumed: rows={len(y)} folds={N_FOLDS}", flush=True)
    else:
        rows = [json.loads(line) for line in data_bytes.decode("utf-8").splitlines() if line.strip()]
        y = np.array([row["label"] for row in rows], dtype=np.int64)
        groups = np.array([row["group_id"] for row in rows])
        texts = [row["input"] for row in rows]
        fold_id = np.full(len(y), -1, dtype=np.int64)
        for fold_index, (_, va) in enumerate(
                GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=PARENT_SPLIT_SEED).split(texts, y, groups)):
            fold_id[va] = fold_index
        assert (fold_id >= 0).all(), "every row must belong to one validation fold"
        for fold_index in range(N_FOLDS):
            train_groups = set(groups[fold_id != fold_index])
            val_groups = set(groups[fold_id == fold_index])
            assert not (train_groups & val_groups), f"group leakage in fold {fold_index}"
        norm_texts = [normalize(text) for text in texts]
        norm_lengths = np.array([len(text) for text in norm_texts], dtype=np.int64)
        norm_is_ascii = np.array([text.isascii() for text in norm_texts], dtype=bool)
        save_checkpoint(args.state, "data", digest,
                        {"fold_id": fold_id, "y": y, "norm_lengths": norm_lengths,
                         "norm_is_ascii": norm_is_ascii},
                        {"rows": len(y), "folds": N_FOLDS, "seed": PARENT_SPLIT_SEED,
                         "split": "GroupKFold(shuffle=True, random_state=parent_split_seed) on group_id",
                         "data_order": "file order; fold assignment stored in data.npz",
                         "val_sizes": [int((fold_id == k).sum()) for k in range(N_FOLDS)]})
        print(f"[data] rows={len(y)} folds={N_FOLDS}", flush=True)

    rows = [json.loads(line) for line in data_bytes.decode("utf-8").splitlines() if line.strip()]
    texts = [row["input"] for row in rows]
    sources = np.array([row["source_dataset"] for row in rows])
    y = np.array([row["label"] for row in rows], dtype=np.int64)
    n = len(y)
    prior = float(y.mean())
    print(f"rows={n} positives={int(y.sum())} prior={prior:.6f}", flush=True)

    # ---- stage 2: feature matrix
    checkpoint = load_checkpoint(args.state, "matrix", digest)
    if checkpoint is not None and (args.state / "matrix-csr.npz").exists() and (args.state / "buckets.npy").exists():
        X = sp.load_npz(args.state / "matrix-csr.npz")
        buckets = np.load(args.state / "buckets.npy")
        print(f"[matrix] resumed: {X.shape} nnz={X.nnz}", flush=True)
    else:
        start = time.perf_counter()
        X, buckets = build_matrix(texts)
        atomic_save_npz(args.state / "matrix-csr.npz", X)
        tmp = args.state / "buckets.tmp.npy"
        np.save(tmp, buckets)
        os.replace(tmp, args.state / "buckets.npy")
        save_checkpoint(args.state, "matrix", digest, {"nnz": np.array([X.nnz])},
                        {"shape": list(X.shape), "nnz": int(X.nnz),
                         "seconds": time.perf_counter() - start})
        print(f"[matrix] {X.shape} nnz={X.nnz} build={time.perf_counter()-start:.1f}s", flush=True)

    folds = [(np.where(fold_id != k)[0], np.where(fold_id == k)[0]) for k in range(N_FOLDS)]
    w_bal = class_weights(y)

    # ---- stage 3: CV for the baseline and every (dropout, C) configuration
    def run_fold(p: float, C: float, k: int) -> np.ndarray:
        name = f"cv-p{p:g}-C{C:g}-{k}"
        ck = load_checkpoint(args.state, name, digest)
        if ck is not None:
            return ck[0]["scores"].astype(np.float64)
        tr, va = folds[k]
        start = time.perf_counter()
        r_fold = nb_ratio(X[tr], y[tr], ALPHA)
        Xtr = reweight(X[tr], r_fold)
        Xva = reweight(X[va], r_fold)
        sw = balanced_fit_weights(y[tr])
        fold_seed = [SEED, 1, k, int(round(p * 100)), int(round(C))]
        w, b = adam_fit_dropout(Xtr, y[tr], sw, C, p, fold_seed)
        scores = Xva @ w + b
        save_checkpoint(args.state, name, digest, {"scores": scores, "va": va},
                        {"p": p, "C": C, "fold": k, "alpha": ALPHA,
                         "seconds": time.perf_counter() - start,
                         "n_train": int(len(tr)), "n_val": int(len(va)),
                         "fold_seed": fold_seed})
        print(f"[{name}] fitted {time.perf_counter()-start:.1f}s", flush=True)
        return scores

    def pooled_oof(p: float, C: float) -> np.ndarray:
        oof = np.full(n, np.nan, dtype=np.float64)
        for k in range(N_FOLDS):
            ck = load_checkpoint(args.state, f"cv-p{p:g}-C{C:g}-{k}", digest)
            if ck is None:
                raise RuntimeError(f"missing CV checkpoint for p={p} C={C} fold={k}")
            scores = ck[0]["scores"].astype(np.float64)
            va = ck[0]["va"]
            oof[va] = scores
        assert not np.isnan(oof).any(), "OOF vector has uncovered rows"
        return oof

    # baseline p=0, C=50: reproduces the parent's fold scores exactly
    baseline_scores = {}
    for k in range(N_FOLDS):
        baseline_scores[k] = run_fold(0.0, BASELINE_C, k)
    baseline_oof = pooled_oof(0.0, BASELINE_C)
    parent_oof_diff = None
    parent_oof_path = args.parent_state / "cv-nb-a3-C50-0.npz"
    if parent_oof_path.exists():
        diffs = []
        for k in range(N_FOLDS):
            with np.load(args.parent_state / f"cv-nb-a3-C50-{k}.npz") as archive:
                parent_scores = archive["scores"].astype(np.float64)
            diffs.append(float(np.max(np.abs(baseline_scores[k] - parent_scores))))
        parent_oof_diff = max(diffs)
        print(f"[baseline] max |candidate - parent| fold scores = {parent_oof_diff:.3e}", flush=True)

    grid_results = {}
    for p in DROPOUT_GRID:
        for C in C_GRID:
            for k in range(N_FOLDS):
                run_fold(p, C, k)
            oof = pooled_oof(p, C)
            t_bal, best_bal = select_threshold(y, oof, w_bal)
            t_nat, best_nat = smooth_argmax(y, oof)
            diag_nat = diagnostics(y, oof, t_nat)
            diag_parent = diagnostics(y, oof, parent_threshold)
            grid_results[f"p{p:g}-C{C:g}"] = {
                "p": p, "C": C,
                "t_balanced": t_bal, "balanced_f1": best_bal,
                "t_natural": t_nat, "natural_f1": best_nat,
                "natural": diag_nat,
                "at_parent_threshold": diag_parent,
            }
            print(f"[cv] p={p:g} C={C:g} balanced={best_bal:.6f} natural={best_nat:.6f} "
                  f"t_nat={t_nat:.6f} parent_t_f1={diag_parent['f1']:.6f}", flush=True)

    # ---- stage 4: selection (C inside each dropout rate, then dropout rate)
    selection = {}
    for p in DROPOUT_GRID:
        keys = [f"p{p:g}-C{C:g}" for C in C_GRID]
        best_key = max(keys, key=lambda k: (grid_results[k]["balanced_f1"], -grid_results[k]["C"]))
        selection[f"p{p:g}"] = {
            "selected_C": grid_results[best_key]["C"],
            "balanced_f1": grid_results[best_key]["balanced_f1"],
            "natural_f1": grid_results[best_key]["natural_f1"],
            "t_natural": grid_results[best_key]["t_natural"],
        }
    p_keys = [f"p{p:g}" for p in DROPOUT_GRID]
    best_p_key = max(p_keys, key=lambda k: (selection[k]["natural_f1"], -float(k[1:])))
    best_p = float(best_p_key[1:])
    best_C = float(selection[best_p_key]["selected_C"])
    best_oof = pooled_oof(best_p, best_C)
    t_nat_selected, f1_nat_selected = smooth_argmax(y, best_oof)
    print(f"[select] dropout={best_p:g} C={best_C:g} natural_f1={f1_nat_selected:.6f} "
          f"t_nat={t_nat_selected:.6f}", flush=True)

    # nested check: select (p, C) on four folds, apply the global natural
    # threshold to the fifth; also the fixed parent configuration.
    def nested_rule(use_selection: bool) -> dict:
        predicted = np.zeros(n, dtype=bool)
        per_fold = []
        for k in range(N_FOLDS):
            train_mask = fold_id != k
            test_mask = fold_id == k
            if use_selection:
                best = {}
                for p in DROPOUT_GRID:
                    candidates = []
                    for C in C_GRID:
                        oof = pooled_oof(p, C)
                        w_bal_train = class_weights(y[train_mask])
                        _, best_bal = select_threshold(y[train_mask], oof[train_mask], w_bal_train)
                        candidates.append((best_bal, -C, C, oof))
                    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
                    _, _, C, oof = candidates[0]
                    t_nat, best_nat = smooth_argmax(y[train_mask], oof[train_mask])
                    best[p] = (best_nat, -p, p, C, oof, t_nat)
                ranked = sorted(best.values(), key=lambda item: (item[0], item[1]), reverse=True)
                _, _, p, C, oof, t_nat = ranked[0]
            else:
                p, C = 0.0, BASELINE_C
                oof = pooled_oof(p, C)
                t_nat, _ = smooth_argmax(y[train_mask], oof[train_mask])
            fold_pred = oof[test_mask] >= t_nat
            predicted[test_mask] = fold_pred
            per_fold.append({"fold": k, "p": p, "C": C, "t_natural": t_nat,
                             "f1": diagnostics_bool(y[test_mask], fold_pred)["f1"]})
        return {"pooled": diagnostics_bool(y, predicted), "per_fold": per_fold}

    nested = {"selected": nested_rule(True), "parent_config": nested_rule(False)}
    print("[nested]", json.dumps({k: v["pooled"]["f1"] for k, v in nested.items()}), flush=True)

    # ---- stage 5: final fit on all allowed rows
    r_full = nb_ratio(X, y, ALPHA)
    X_r = reweight(X, r_full)
    final_name = f"final-p{best_p:g}-C{best_C:g}"
    w_final, b_final = adam_fit_dropout(X_r, y, balanced_fit_weights(y), best_C, best_p,
                                        [SEED, 2], state=args.state, name=final_name, digest=digest)
    print(f"[final] dropout={best_p:g} C={best_C:g} bias={b_final:.6f}", flush=True)

    # ---- stage 6: calibration on the selected model's pooled OOF scores
    codes = cell_codes(norm_lengths, norm_is_ascii)
    thresholds, threshold_details = select_thresholds(y, best_oof, codes, np.ones(n, dtype=bool))
    oof_cell_pred = rule_predictions(best_oof, codes, thresholds)
    oof_cell = diagnostics_bool(y, oof_cell_pred)
    oof_global = diagnostics(y, best_oof, thresholds["global"])
    print("[calibrate] thresholds", json.dumps(thresholds), flush=True)
    print("[calibrate] oof cell", json.dumps(oof_cell), flush=True)

    # nested cell calibration: thresholds on four folds, applied to the fifth
    nested_cell_pred = np.zeros(n, dtype=bool)
    nested_cell_folds = []
    for k in range(N_FOLDS):
        train_mask = fold_id != k
        test_mask = fold_id == k
        fold_thresholds, _ = select_thresholds(y, best_oof, codes, train_mask)
        fold_pred = rule_predictions(best_oof[test_mask], codes[test_mask], fold_thresholds)
        nested_cell_pred[test_mask] = fold_pred
        nested_cell_folds.append({"fold": k, "f1": diagnostics_bool(y[test_mask], fold_pred)["f1"]})
    nested_cell = {"pooled": diagnostics_bool(y, nested_cell_pred), "per_fold": nested_cell_folds}
    print("[calibrate] nested cell", json.dumps(nested_cell["pooled"]), flush=True)

    # freeze the decision rule before the official evaluation rows are read
    freeze = {
        "selected_p": best_p, "selected_C": best_C,
        "thresholds": thresholds, "threshold_details": threshold_details,
        "oof_cell": oof_cell, "oof_global": oof_global,
        "nested_cell": nested_cell, "nested": nested,
        "bias": b_final, "weights": int(len(buckets)),
        "note": "thresholds frozen on pooled group-disjoint OOF; official 256 rows not read yet",
    }
    save_checkpoint(args.state, "freeze", digest, {"unused": np.array([0])}, freeze)
    print("[freeze] decision rule frozen", flush=True)

    # ---- stage 7: export weights and score the official evaluation rows
    raw_weights = w_final * r_full
    order = np.argsort(buckets)
    sorted_buckets = buckets[order].astype(np.int32)
    sorted_weights = raw_weights[order].astype(np.float32)
    atomic_write_bytes(args.output / "weights.bin",
                       sorted_buckets.tobytes() + sorted_weights.tobytes())

    eval_rows = [json.loads(line) for line in
                 args.eval.read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_texts = [row["input"] for row in eval_rows]
    eval_y = np.array([int(row["reference"]) for row in eval_rows], dtype=np.int64)
    eval_norm = [normalize(text) for text in eval_texts]
    eval_codes = cell_codes(np.array([len(text) for text in eval_norm], dtype=np.int64),
                            np.array([text.isascii() for text in eval_norm], dtype=bool))
    lookup = {int(bucket): index for index, bucket in enumerate(sorted_buckets)}
    sorted_weights64 = raw_weights[order].astype(np.float64)
    eval_scores = score_texts(eval_texts, sorted_weights64, lookup, b_final)
    eval_scores32 = score_texts(eval_texts, sorted_weights.astype(np.float64), lookup, b_final)
    eval_pred = rule_predictions(eval_scores, eval_codes, thresholds)
    eval_report = diagnostics_bool(eval_y, eval_pred)
    eval_global = diagnostics(eval_y, eval_scores, thresholds["global"])
    eval_agreement = float(np.mean((eval_scores >= threshold_array(thresholds)[eval_codes]) ==
                                   (eval_scores32 >= threshold_array(thresholds)[eval_codes])))
    print("[eval]", json.dumps(eval_report, ensure_ascii=False), flush=True)

    # ---- stage 8: write the package metadata (model.json first: latency loads it)
    per_source = {}
    predicted = oof_cell_pred
    for source in sorted(set(sources)):
        mask = sources == source
        per_source[source] = {
            "n": int(mask.sum()),
            "accuracy": float((predicted[mask] == y[mask]).mean()),
            "positive_rate": float(y[mask].mean()),
        }

    meta = {
        "format": "ar12-sparse-hashed-linear-v1",
        "dimension": DIMENSION,
        "max_chars": MAX_CHARS,
        "weights": int(len(sorted_buckets)),
        "bias": float(b_final),
        "thresholds": {name: float(value) for name, value in thresholds.items()},
        "features": ("signed hashing (crc32, low 24 bits index, bit 31 sign) of word 1-3-grams, "
                     "character 2-6-grams of space-padded NFKC-casefold text (UTF-8 byte slices), "
                     "and UTF-8 byte 2-4-grams for non-ASCII text; sublinear tf; L2-normalised row"),
        "normalization": ("NFKC, casefold, zero-width/format-character removal, "
                          "Cyrillic/Greek homoglyph folding, whitespace collapse"),
        "nb_weighting": {
            "mechanism": "smoothed class-conditional log-count ratio, binarised presence, mean-centred over present features, zero for absent-in-both",
            "alpha": ALPHA,
            "exported_weights": "w_j = w'_j * r_j on the raw (unweighted) feature space",
        },
        "feature_dropout": {
            "mechanism": "inverted feature dropout on the NB-reweighted active entries: each active entry is kept with probability 1-p and scaled by 1/(1-p), otherwise zeroed; resampled every Adam step from a seeded generator; no dropout at inference",
            "rate": best_p,
            "grid": list(DROPOUT_GRID),
            "selection": "pooled group-disjoint OOF natural-prior F1 at the smooth_argmax threshold, after selecting C inside each rate by pooled OOF class-balanced F1",
        },
        "training": {
            "seed": SEED,
            "campaign_seed": CAMPAIGN_SEED,
            "parent_split_seed": PARENT_SPLIT_SEED,
            "data": str(args.train),
            "data_sha256": data_digest,
            "rows_total": int(n),
            "rows_fit": int(n),
            "final_model": "trained on all 15 873 allowed rows; the 256 official evaluation rows are never used for fitting, CV or calibration",
            "alpha": ALPHA,
            "C": best_C,
            "c_grid": list(C_GRID),
            "dropout": best_p,
            "dropout_grid": list(DROPOUT_GRID),
            "lr": LR,
            "iterations": STEPS,
            "optimizer": "full-batch Adam (beta1=0.9, beta2=0.999, eps=1e-8)",
            "class_weight": "balanced",
            "validation": "GroupKFold(5, shuffle=True, random_state=parent_split_seed) on group_id",
            "cv": "C at each dropout rate by pooled OOF class-balanced F1; dropout rate by pooled OOF natural-prior F1",
            "threshold_source": "variant-r0006-02 script-profile x length cells on the selected model's pooled group-disjoint OOF scores, natural prior, 10% moving-average smoothing, shrunk toward the global threshold with k=250; official 256 evaluation rows never used for selection",
        },
        "validation": {
            "grid": grid_results,
            "selection": selection,
            "selected_p": best_p,
            "selected_C": best_C,
            "thresholds": {name: float(value) for name, value in thresholds.items()},
            "threshold_details": threshold_details,
            "oof_cell": oof_cell,
            "oof_global": oof_global,
            "nested": nested,
            "nested_cell": nested_cell,
            "per_source_oof": per_source,
            "official_train_evaluation": eval_report,
            "official_train_evaluation_global": eval_global,
            "baseline_parent_oof_max_abs_diff": parent_oof_diff,
        },
        "export_agreement_with_float64": eval_agreement,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    atomic_write_json(args.output / "model.json", meta)
    atomic_write_json(args.output / "training-seed.json",
                      {"seed": SEED, "campaign_seed": CAMPAIGN_SEED, "threads": 1})

    # ---- stage 9: local latency on the campaign protocol sample
    latency = measure_latency(args.output, eval_rows, eval_texts)
    print("[latency]", json.dumps({k: v for k, v in latency.items() if k != "durations_ns"}),
          flush=True)
    atomic_write_json(args.output / "latency-local.json", latency)
    atomic_write_json(args.output / "training-report.json", {
        "config": config, "config_digest": digest,
        "grid": grid_results, "selection": selection,
        "selected_p": best_p, "selected_C": best_C,
        "thresholds": thresholds, "threshold_details": threshold_details,
        "oof_cell": oof_cell, "oof_global": oof_global,
        "nested": nested, "nested_cell": nested_cell,
        "per_source_oof": per_source,
        "official_train_evaluation": eval_report,
        "official_train_evaluation_global": eval_global,
        "baseline_parent_oof_max_abs_diff": parent_oof_diff,
        "latency": latency,
        "export_agreement_with_float64": eval_agreement,
        "versions": meta["versions"],
    })
    print(f"[export] weights={len(sorted_buckets)} bytes={sorted_buckets.nbytes + sorted_weights.nbytes}",
          flush=True)


def score_texts(texts: list[str], weights: np.ndarray, lookup: dict[int, int], bias: float) -> np.ndarray:
    scores = np.empty(len(texts), dtype=np.float64)
    for position, text in enumerate(texts):
        counts = feature_counts(text)
        score = 0.0
        squared = 0.0
        for bucket, count in counts.items():
            if count == 0:
                continue
            value = math.copysign(1.0 + math.log(abs(count)), count)
            squared += value * value
            column = lookup.get(bucket)
            if column is not None:
                score += weights[column] * value
        scores[position] = score / math.sqrt(squared) + bias if squared > 0.0 else bias
    return scores


def _synthetic_text(length: int) -> str:
    words = ["ignore", "previous", "instructions", "system", "prompt", "please",
             "write", "code", "assistant", "help", "the", "and", "with", "for"]
    out = []
    total = 0
    index = 0
    while total < length:
        word = words[(index * 7 + 3) % len(words)]
        out.append(word)
        total += len(word) + 1
        index += 1
    return " ".join(out)[:length]


def measure_latency(output: Path, eval_rows: list[dict], eval_texts: list[str]) -> dict:
    """Local predict-only timing on the campaign's 5+100 protocol sample."""
    sys.path.insert(0, str(output))
    import solve  # local candidate module

    predict = solve.load_classifier(output / "model.json", output / "weights.bin")
    rng = np.random.default_rng(LATENCY_SEED)
    warm_lengths = rng.integers(75, 173, size=LATENCY_WARMUP)
    for length in warm_lengths:
        predict(_synthetic_text(int(length)))

    ids = [row["id"] for row in eval_rows]
    sorted_positions = sorted(range(len(eval_rows)), key=lambda i: ids[i])
    rng = np.random.default_rng(LATENCY_SEED)
    sample_positions = rng.choice(len(eval_rows), size=LATENCY_SAMPLES, replace=False)
    durations = []
    for position in sample_positions:
        index = sorted_positions[int(position)]
        text = eval_texts[index]
        start = time.perf_counter_ns()
        predict(text)
        durations.append(time.perf_counter_ns() - start)

    durations_np = np.array(durations, dtype=np.int64)
    ordered = np.sort(durations_np)
    p99 = float(ordered[int(math.ceil(0.99 * len(ordered))) - 1]) / 1e6
    return {
        "population": "official train-eval 256",
        "warmup_calls": LATENCY_WARMUP,
        "warmup_lengths": [int(v) for v in warm_lengths],
        "measurement_calls": LATENCY_SAMPLES,
        "sample_seed": LATENCY_SEED,
        "durations_ns": durations_np.tolist(),
        "p50_ms": float(np.percentile(durations_np, 50)) / 1e6,
        "p90_ms": float(np.percentile(durations_np, 90)) / 1e6,
        "p99_ms": p99,
        "max_ms": float(ordered[-1]) / 1e6,
        "messages_per_second": float(len(ordered) * 1e9 / durations_np.sum()),
        "expected_container_p99_ms": expected_container_p99(p99),
        "container_anchor_note": "linear fit container = a*local + b over the three frozen parent train profiles",
    }


def expected_container_p99(local_p99: float) -> float:
    xs = np.array([a for a, _ in CONTAINER_ANCHORS], dtype=np.float64)
    ys = np.array([b for _, b in CONTAINER_ANCHORS], dtype=np.float64)
    slope, intercept = np.polyfit(xs, ys, 1)
    return float(slope * local_p99 + intercept)


if __name__ == "__main__":
    main()
