"""Train the AR-12 extended-hash pruned NB-weighted linear classifier.

Candidate variant-r0007-01 (parent variant-r0004-01, public 0.97424).

Mechanism:

* the feature space is the parent's signed-hash pipeline moved to 2^26
  buckets (crc32, low 26 bits index, bit 30 sign) and extended with two
  longer-range blocks: word 4-5-grams and character 7-8-grams, on top of the
  parent's word 1-3, character 2-6 and UTF-8 byte 2-4 blocks;
* each block is pruned to its top-K buckets by the training-only combined
  score ``|r_j| * log1p(df_j)``, where ``df_j`` is the document frequency and
  ``r_j`` the smoothed NB log-count ratio; the union of the per-block top-K
  buckets is kept and the total is capped at about 1.5M active features;
* the merged matrix is restricted to the union, the NB log-count ratio is
  recomputed on the merged fitting matrix, and the same L2 logistic model is
  fitted on the reweighted features; the exported weight vector is
  ``w_j = w'_j * r_j``, so prediction stays a single sparse dot product over
  the raw feature space;
* ``alpha``, ``K`` and ``C`` are selected by pooled out-of-fold natural-prior
  F1 on the parent's frozen ``GroupKFold(5, shuffle=True,
  random_state=2184337686)`` split, so the comparison with r0004-01 is paired;
* the decision threshold is the natural-prior ``smooth_argmax`` point on the
  same pooled OOF scores (the r0004-01 procedure);
* the final model is refitted on all 15 873 allowed rows.

Pipeline (each stage is checkpointed under ``--state`` and skipped on resume):

1. ``data``      load allowed rows and the parent's frozen 5-fold split;
2. ``matrix``    hash the extended feature set into a compact CSR matrix and
                  record the block of every bucket;
3. ``cv``        for each alpha/K/C, fit the NB-weighted model per fold and
                  store the out-of-fold scores;
4. ``select``    choose alpha/K/C by pooled OOF natural-prior F1 and freeze
                  the natural-prior threshold;
5. ``final``     refit on all allowed rows with the selected config,
                  checkpointing the Adam state every 50 steps;
6. ``bootstrap`` group bootstrap of the F1-optimal threshold (reporting only);
7. ``export``    write the sparse weights, model.json, reports and the local
                  latency measurement;
8. ``eval``      post-freeze diagnostics on the 256 official evaluation rows.

Only ``/workspace/data/train.jsonl`` (the 15 873 allowed rows) is read for
fitting, CV, feature selection and threshold selection.  The 256 official
train-evaluation rows are read once, after the model is frozen, only to report
held-out diagnostics.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import zlib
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __package__:
    from .solve import (DIMENSION, MAX_CHARS, MASK, SALT_BYTE, SALT_CHAR,
                        SALT_WORD, _WORD, _byte_offsets, feature_counts,
                        normalize)
else:
    from solve import (DIMENSION, MAX_CHARS, MASK, SALT_BYTE, SALT_CHAR,
                       SALT_WORD, _WORD, _byte_offsets, feature_counts,
                       normalize)

SEED = 441174225
CAMPAIGN_SEED = 42
OUTER_SEED = 2184337686
ALPHA_GRID = (2.0, 3.0)
K_GRID = (250000, 350000)
C_GRID = (50.0, 200.0, 500.0)
N_FOLDS = 5
LR = 0.02
STEPS = 200
CHECKPOINT_EVERY = 50
THRESHOLD_GRID = 2001
SMOOTH_FRACTION = 0.10
BOOTSTRAP_ROUNDS = 1000
BOOTSTRAP_GRID = 401
BLOCK_NAMES = ("word13", "word45", "char26", "char78", "byte24")
BLOCK_W13, BLOCK_W45, BLOCK_C26, BLOCK_C78, BLOCK_B24 = range(5)
# container p99 anchors: (local p99 ms, measured container p99 ms) for the
# three frozen parent packages, used only to report an expected container p99.
CONTAINER_ANCHORS = ((0.338, 1.120388), (0.362, 0.825705), (1.42, 2.704955))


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


def _rng_state(seed: int) -> dict:
    generator = np.random.default_rng(seed)
    return json.loads(json.dumps(generator.bit_generator.state, default=int))


# ------------------------------------------------------------------- features

def tagged_counts(text: str) -> tuple[dict[int, int], dict[int, int]]:
    """Signed hashed counts plus the block of every bucket (priority order).

    The five blocks are word 1-3, word 4-5, character 2-6, character 7-8 and
    UTF-8 byte 2-4.  When two blocks collide on one bucket the lowest block id
    wins, so the bucket competes in the earlier block's top-K.
    """
    norm = normalize(text)
    counts: dict[int, int] = {}
    blocks: dict[int, int] = {}
    get = counts.get
    crc32 = zlib.crc32
    mask = MASK

    def add(h: int, block: int) -> None:
        key = h & mask
        counts[key] = get(key, 0) + 1 - ((h >> 30) & 2)
        if block < blocks.get(key, 99):
            blocks[key] = block

    words = _WORD.findall(norm)
    nwords = len(words)
    for index in range(nwords):
        word = words[index]
        add(crc32(word.encode("utf-8")) ^ SALT_WORD, BLOCK_W13)
        if index + 1 < nwords:
            add(crc32((word + " " + words[index + 1]).encode("utf-8")) ^ SALT_WORD, BLOCK_W13)
            if index + 2 < nwords:
                add(crc32((word + " " + words[index + 1] + " " + words[index + 2]).encode("utf-8")) ^ SALT_WORD, BLOCK_W13)
                if index + 3 < nwords:
                    add(crc32((word + " " + words[index + 1] + " " + words[index + 2]
                               + " " + words[index + 3]).encode("utf-8")) ^ SALT_WORD, BLOCK_W45)
                    if index + 4 < nwords:
                        add(crc32((word + " " + words[index + 1] + " " + words[index + 2]
                                   + " " + words[index + 3] + " " + words[index + 4]).encode("utf-8")) ^ SALT_WORD, BLOCK_W45)

    padded = " " + norm + " "
    data = padded.encode("utf-8")
    length = len(padded)
    if padded.isascii():
        for size in (2, 3, 4, 5, 6):
            for start in range(length - size + 1):
                add(crc32(data[start:start + size]) ^ SALT_CHAR, BLOCK_C26)
        for size in (7, 8):
            for start in range(length - size + 1):
                add(crc32(data[start:start + size]) ^ SALT_CHAR, BLOCK_C78)
    else:
        offsets = _byte_offsets(padded)
        for size in (2, 3, 4, 5, 6):
            for start in range(length - size + 1):
                add(crc32(data[offsets[start]:offsets[start + size]]) ^ SALT_CHAR, BLOCK_C26)
        for size in (7, 8):
            for start in range(length - size + 1):
                add(crc32(data[offsets[start]:offsets[start + size]]) ^ SALT_CHAR, BLOCK_C78)
        nbytes = len(data)
        for size in (2, 3, 4):
            for start in range(nbytes - size + 1):
                add(crc32(data[start:start + size]) ^ SALT_BYTE, BLOCK_B24)
    return counts, blocks


def build_matrix(texts: list[str]) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """Hash every message into a compact CSR row; return buckets and block tags."""
    vocab: dict[int, int] = {}
    indices = array("i")
    data = array("d")
    indptr = array("q", [0])
    block_of_col = array("b")
    for text in texts:
        counts, blocks = tagged_counts(text)
        for bucket, count in counts.items():
            if count == 0:
                continue
            column = vocab.get(bucket)
            if column is None:
                column = len(vocab)
                vocab[bucket] = column
                block_of_col.append(blocks[bucket])
            indices.append(column)
            data.append(math.copysign(1.0 + math.log(abs(count)), count))
        indptr.append(len(indices))
    matrix = sp.csr_matrix(
        (np.frombuffer(data, dtype=np.float64), np.frombuffer(indices, dtype=np.int32),
         np.frombuffer(indptr, dtype=np.int64)),
        shape=(len(texts), len(vocab)),
    )
    sp_normalize(matrix)
    buckets = np.empty(len(vocab), dtype=np.int64)
    for bucket, column in vocab.items():
        buckets[column] = bucket
    return matrix, buckets, np.frombuffer(block_of_col, dtype=np.int8)


def sp_normalize(matrix: sp.csr_matrix) -> None:
    """In-place L2 row normalisation."""
    squared = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
    norms = np.sqrt(squared)
    norms[norms == 0.0] = 1.0
    matrix.data /= np.repeat(norms, np.diff(matrix.indptr))


def nb_stats(X: sp.csr_matrix, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Training-only document frequency and NB log-count ratio."""
    Xb = X.copy()
    Xb.data = np.ones_like(Xb.data)
    df = np.asarray(Xb.sum(axis=0)).ravel()
    pos = np.asarray(Xb[y == 1].sum(axis=0)).ravel()
    neg = np.asarray(Xb[y == 0].sum(axis=0)).ravel()
    present = (pos > 0) | (neg > 0)
    p = pos + alpha
    q = neg + alpha
    r = np.log((p / p.sum()) / (q / q.sum()))
    if present.any():
        r -= float(r[present].mean())
    r[~present] = 0.0
    return df, r


def select_columns(df: np.ndarray, r: np.ndarray, block_of_col: np.ndarray, k: int) -> np.ndarray:
    """Union of the per-block top-K buckets by |r| * log1p(df)."""
    score = np.abs(r) * np.log1p(df)
    selected = []
    for block in range(len(BLOCK_NAMES)):
        idx = np.where(block_of_col == block)[0]
        if len(idx) == 0:
            continue
        order = np.argsort(-score[idx], kind="stable")
        selected.append(idx[order[:k]])
    return np.sort(np.concatenate(selected))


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


def f1_curve(y: np.ndarray, scores: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Vectorised unweighted F1 for every threshold in ``grid``."""
    predicted = scores[None, :] >= grid[:, None]
    positive = y == 1
    tp = np.sum(predicted & positive[None, :], axis=1)
    fp = np.sum(predicted & ~positive[None, :], axis=1)
    npos = int(positive.sum())
    denom = tp + fp + npos
    return np.where(denom > 0, 2.0 * tp / denom, 0.0)


def smooth_argmax(y: np.ndarray, scores: np.ndarray, weights: np.ndarray,
                  grid: np.ndarray, fraction: float) -> tuple[float, float]:
    values = np.array([weighted_f1(y, scores, float(t), weights) for t in grid])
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
        "predicted_positive_rate": float(predicted.mean()),
    }


# ---------------------------------------------------------------------- adam

def adam_fit_plain(X, y: np.ndarray, sample_weight: np.ndarray, C: float):
    """Full-batch Adam on the L2 logistic objective, no checkpointing (CV folds)."""
    n, dimension = X.shape
    w = np.zeros(dimension, dtype=np.float64)
    b = 0.0
    m = np.zeros(dimension, dtype=np.float64)
    v = np.zeros(dimension, dtype=np.float64)
    mb = vb = 0.0
    Xt = X.T.tocsr()
    yf = y.astype(np.float64)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for step in range(1, STEPS + 1):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        residual = sample_weight * (p - yf) * C
        grad_w = w + Xt @ residual
        grad_b = float(residual.sum())
        m = beta1 * m + (1 - beta1) * grad_w
        v = beta2 * v + (1 - beta2) * (grad_w * grad_w)
        mb = beta1 * mb + (1 - beta1) * grad_b
        vb = beta2 * vb + (1 - beta2) * grad_b * grad_b
        w -= LR * (m / (1 - beta1 ** step)) / (np.sqrt(v / (1 - beta2 ** step)) + eps)
        b -= LR * (mb / (1 - beta1 ** step)) / (math.sqrt(vb / (1 - beta2 ** step)) + eps)
    return w, b


def adam_fit(X, y: np.ndarray, sample_weight: np.ndarray, C: float, state: Path,
             name: str, digest: str):
    """Full-batch Adam on the L2 logistic objective, resumable every 50 steps."""
    n, dimension = X.shape
    resumed = load_checkpoint(state, name, digest)
    if resumed is not None:
        arrays, meta = resumed
        w = arrays["w"].astype(np.float64)
        m = arrays["m"].astype(np.float64)
        v = arrays["v"].astype(np.float64)
        b = float(meta["b"])
        mb = float(meta["mb"])
        vb = float(meta["vb"])
        start = int(meta["t"])
        print(f"[{name}] resumed at step {start}/{STEPS}", flush=True)
    else:
        w = np.zeros(dimension, dtype=np.float64)
        m = np.zeros(dimension, dtype=np.float64)
        v = np.zeros(dimension, dtype=np.float64)
        b = mb = vb = 0.0
        start = 0
        print(f"[{name}] starting from step 0/{STEPS}", flush=True)

    Xt = X.T.tocsr()
    yf = y.astype(np.float64)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for step in range(start + 1, STEPS + 1):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        residual = sample_weight * (p - yf) * C
        grad_w = w + Xt @ residual
        grad_b = float(residual.sum())
        m = beta1 * m + (1 - beta1) * grad_w
        v = beta2 * v + (1 - beta2) * (grad_w * grad_w)
        mb = beta1 * mb + (1 - beta1) * grad_b
        vb = beta2 * vb + (1 - beta2) * grad_b * grad_b
        w -= LR * (m / (1 - beta1 ** step)) / (np.sqrt(v / (1 - beta2 ** step)) + eps)
        b -= LR * (mb / (1 - beta1 ** step)) / (math.sqrt(vb / (1 - beta2 ** step)) + eps)
        if step % CHECKPOINT_EVERY == 0 or step == STEPS:
            save_checkpoint(state, name, digest, {"w": w, "m": m, "v": v},
                            {"b": b, "mb": mb, "vb": vb, "t": step, "C": C})
    return w, b


# ---------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("/workspace/data/train.jsonl"))
    parser.add_argument("--eval", type=Path, default=Path("/workspace/data/evaluation.arena.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.state.mkdir(parents=True, exist_ok=True)

    data_bytes = args.train.read_bytes()
    data_digest = hashlib.sha256(data_bytes).hexdigest()
    config = {
        "candidate": "variant-r0007-01",
        "parent": "variant-r0004-01",
        "seed": SEED, "campaign_seed": CAMPAIGN_SEED, "outer_seed": OUTER_SEED,
        "alpha_grid": list(ALPHA_GRID), "k_grid": list(K_GRID), "c_grid": list(C_GRID),
        "n_folds": N_FOLDS, "lr": LR, "steps": STEPS,
        "checkpoint_every": CHECKPOINT_EVERY,
        "threshold_grid": THRESHOLD_GRID, "smooth_fraction": SMOOTH_FRACTION,
        "bootstrap_rounds": BOOTSTRAP_ROUNDS, "bootstrap_grid": BOOTSTRAP_GRID,
        "dimension": DIMENSION, "max_chars": MAX_CHARS, "data_sha256": data_digest,
        "blocks": list(BLOCK_NAMES),
        "nb_center": "present", "nb_presence": "binarised",
        "selection_score": "abs(r) * log1p(df) per block, top-K per block, union",
        "split": "parent frozen GroupKFold(5, shuffle=True, random_state=2184337686)",
    }
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    print("config digest", digest, flush=True)

    # ---- stage 1: data + the parent's frozen group-disjoint folds
    checkpoint = load_checkpoint(args.state, "data", digest)
    if checkpoint is not None:
        fold_id = checkpoint[0]["fold_id"]
        y = checkpoint[0]["y"]
        print(f"[data] resumed: rows={len(y)} folds={N_FOLDS}", flush=True)
    else:
        rows = [json.loads(line) for line in data_bytes.decode("utf-8").splitlines() if line.strip()]
        y = np.array([row["label"] for row in rows], dtype=np.int64)
        groups = np.array([row["group_id"] for row in rows])
        texts = [row["input"] for row in rows]
        fold_id = np.full(len(y), -1, dtype=np.int64)
        for fold_index, (_, va) in enumerate(
                GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=OUTER_SEED).split(texts, y, groups)):
            fold_id[va] = fold_index
        assert (fold_id >= 0).all(), "every row must belong to one validation fold"
        for fold_index in range(N_FOLDS):
            train_groups = set(groups[fold_id != fold_index])
            val_groups = set(groups[fold_id == fold_index])
            assert not (train_groups & val_groups), f"group leakage in fold {fold_index}"
        save_checkpoint(args.state, "data", digest, {"fold_id": fold_id, "y": y},
                        {"rows": len(y), "folds": N_FOLDS, "seed": OUTER_SEED,
                         "split": "GroupKFold(shuffle=True, random_state=2184337686) on group_id",
                         "data_order": "file order; fold assignment stored in data.npz",
                         "val_sizes": [int((fold_id == k).sum()) for k in range(N_FOLDS)]})
        print(f"[data] rows={len(y)} folds={N_FOLDS}", flush=True)

    # reload rows only after the fold checkpoint exists so resume is cheap
    rows = [json.loads(line) for line in data_bytes.decode("utf-8").splitlines() if line.strip()]
    texts = [row["input"] for row in rows]
    sources = np.array([row["source_dataset"] for row in rows])
    groups = np.array([row["group_id"] for row in rows])
    y = np.array([row["label"] for row in rows], dtype=np.int64)
    n = len(y)
    prior = float(y.mean())
    prior_log_odds = math.log(prior / (1.0 - prior))
    print(f"rows={n} positives={int(y.sum())} prior={prior:.6f}", flush=True)

    # ---- stage 2: extended feature matrix
    checkpoint = load_checkpoint(args.state, "matrix", digest)
    if checkpoint is not None and (args.state / "matrix-csr.npz").exists() \
            and (args.state / "buckets.npy").exists() and (args.state / "block-of-col.npy").exists():
        X = sp.load_npz(args.state / "matrix-csr.npz")
        buckets = np.load(args.state / "buckets.npy")
        block_of_col = np.load(args.state / "block-of-col.npy")
        print(f"[matrix] resumed: {X.shape} nnz={X.nnz}", flush=True)
    else:
        start = time.perf_counter()
        X, buckets, block_of_col = build_matrix(texts)
        atomic_save_npz(args.state / "matrix-csr.npz", X)
        for name, array_ in (("buckets.npy", buckets), ("block-of-col.npy", block_of_col)):
            tmp = args.state / (name[:-4] + ".tmp.npy")
            np.save(tmp, array_)
            os.replace(tmp, args.state / name)
        save_checkpoint(args.state, "matrix", digest, {"nnz": np.array([X.nnz])},
                        {"shape": list(X.shape), "nnz": int(X.nnz),
                         "blocks": {name: int((block_of_col == i).sum())
                                    for i, name in enumerate(BLOCK_NAMES)},
                         "seconds": time.perf_counter() - start})
        print(f"[matrix] {X.shape} nnz={X.nnz} build={time.perf_counter()-start:.1f}s", flush=True)

    # consistency check: the tagged extractor must reproduce solve.feature_counts
    probe_positions = list(range(0, n, max(1, n // 200)))[:200]
    for position in probe_positions:
        merged = {k: v for k, v in tagged_counts(texts[position])[0].items() if v != 0}
        reference = {k: v for k, v in feature_counts(texts[position]).items() if v != 0}
        assert merged == reference, f"tagged extraction diverges at row {position}"
    print(f"[matrix] consistency with solve.feature_counts verified on {len(probe_positions)} rows", flush=True)

    folds = [(np.where(fold_id != k)[0], np.where(fold_id == k)[0]) for k in range(N_FOLDS)]
    w_all = class_weights(y)

    # ---- stage 3: CV over alpha, K and C
    stats_cache: dict[tuple[float, int], tuple[np.ndarray, np.ndarray]] = {}
    cols_cache: dict[tuple[float, int, int], np.ndarray] = {}
    rsel_cache: dict[tuple[float, int, int], np.ndarray] = {}

    def prepare(alpha: float, k: int) -> None:
        for fold, (tr, _) in enumerate(folds):
            key = (alpha, fold)
            if key not in stats_cache:
                df, r = nb_stats(X[tr], y[tr], alpha)
                stats_cache[key] = (df, r)
            df, r = stats_cache[key]
            cols = select_columns(df, r, block_of_col, k)
            cols_cache[(alpha, k, fold)] = cols
            rsel_cache[(alpha, k, fold)] = r[cols]

    def run_config(alpha: float, k: int, C: float) -> dict:
        tag = f"a{alpha:g}-K{k}-C{C:g}"
        oof = np.zeros(n, dtype=np.float64)
        for fold, (tr, va) in enumerate(folds):
            name = f"cv-{tag}-{fold}"
            ck = load_checkpoint(args.state, name, digest)
            if ck is not None:
                scores = ck[0]["scores"].astype(np.float64)
                print(f"[{name}] resumed", flush=True)
            else:
                start = time.perf_counter()
                cols = cols_cache[(alpha, k, fold)]
                r_sel = rsel_cache[(alpha, k, fold)]
                Xtr = reweight(X[tr][:, cols], r_sel)
                Xva = reweight(X[va][:, cols], r_sel)
                w, b = adam_fit_plain(Xtr, y[tr], balanced_fit_weights(y[tr]), C)
                scores = Xva @ w + b
                save_checkpoint(args.state, name, digest, {"scores": scores, "va": va},
                                {"tag": tag, "alpha": alpha, "K": k, "C": C, "fold": fold,
                                 "seconds": time.perf_counter() - start,
                                 "n_train": int(len(tr)), "n_val": int(len(va)),
                                 "selected": int(len(cols))})
                print(f"[{name}] fitted {time.perf_counter()-start:.1f}s", flush=True)
            oof[va] = scores
        grid = np.linspace(float(oof.min()), float(oof.max()), THRESHOLD_GRID)
        threshold, best = smooth_argmax(y, oof, np.ones(n), grid, SMOOTH_FRACTION)
        predicted = oof >= threshold
        tp = int(np.sum(predicted & (y == 1)))
        fp = int(np.sum(predicted & (y == 0)))
        fn = int(np.sum(~predicted & (y == 1)))
        raw_f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        result = {
            "tag": tag, "alpha": alpha, "K": k, "C": C,
            "selected": int(len(cols_cache[(alpha, k, 0)])),
            "f1": best, "raw_f1": raw_f1, "threshold": threshold,
            "diagnostics": diagnostics(y, oof, threshold),
        }
        print(f"[cv] {tag} pooled_F1={best:.6f} raw={raw_f1:.6f} thr={threshold:.4f}", flush=True)
        return result, oof

    results = {}
    oof_scores = {}
    for alpha in ALPHA_GRID:
        for k in K_GRID:
            prepare(alpha, k)
    for alpha in ALPHA_GRID:
        for k in K_GRID:
            for C in C_GRID:
                result, oof = run_config(alpha, k, C)
                results[result["tag"]] = result
                oof_scores[result["tag"]] = oof

    # ---- stage 4: select alpha/K/C by pooled OOF natural-prior F1
    checkpoint = load_checkpoint(args.state, "select", digest)
    if checkpoint is not None:
        meta = checkpoint[1]
        selected_tag = meta["selected_tag"]
        t_nat = float(meta["t_natural"])
        t_bal = float(meta["t_balanced"])
        t_shift = float(meta["t_prior_shift"])
        print(f"[select] resumed: {selected_tag} natural={t_nat:.6f}", flush=True)
    else:
        best_tag = max(results, key=lambda t: (results[t]["f1"], -results[t]["K"],
                                               -results[t]["C"], -results[t]["alpha"]))
        selected_tag = best_tag
        oof_best = oof_scores[selected_tag]
        grid = np.linspace(float(oof_best.min()), float(oof_best.max()), THRESHOLD_GRID)
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        w_bal = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg)
        t_nat, nat_curve = smooth_argmax(y, oof_best, np.ones(n), grid, SMOOTH_FRACTION)
        t_bal, bal_curve = smooth_argmax(y, oof_best, w_bal, grid, SMOOTH_FRACTION)
        t_shift = t_bal - prior_log_odds
        save_checkpoint(args.state, "select", digest,
                        {"threshold": np.array([t_nat])},
                        {"selected_tag": selected_tag,
                         "selected_alpha": results[selected_tag]["alpha"],
                         "selected_K": results[selected_tag]["K"],
                         "selected_C": results[selected_tag]["C"],
                         "t_natural": t_nat, "t_balanced": t_bal, "t_prior_shift": t_shift,
                         "prior": prior, "prior_log_odds": prior_log_odds,
                         "natural_curve_max": nat_curve, "balanced_curve_max": bal_curve,
                         "procedure": "smooth_argmax(10% moving average) on unweighted F1",
                         "source": "pooled out-of-fold group-disjoint scores only; official 256 rows never used"})
        print(f"[select] {selected_tag} natural={t_nat:.6f} balanced={t_bal:.6f} shift={t_shift:.6f}", flush=True)

    selected_alpha = float(results[selected_tag]["alpha"])
    selected_k = int(results[selected_tag]["K"])
    selected_C = float(results[selected_tag]["C"])
    oof_best = oof_scores[selected_tag]

    # ---- stage 5: final fit on all allowed rows
    df_full, r_full = nb_stats(X, y, selected_alpha)
    cols = select_columns(df_full, r_full, block_of_col, selected_k)
    r_sel = r_full[cols]
    Xk = X[:, cols]
    Xr = reweight(Xk, r_sel)
    w_final, b_final = adam_fit(Xr, y, balanced_fit_weights(y), selected_C,
                                args.state, f"final-{selected_tag}", digest)
    print(f"[final] {selected_tag} cols={len(cols)} bias={b_final:.4f}", flush=True)

    raw_weights = w_final * r_sel
    selected_buckets = buckets[cols]
    order = np.argsort(selected_buckets)
    sorted_buckets = selected_buckets[order].astype(np.int32)
    sorted_weights = raw_weights[order].astype(np.float32)
    atomic_write_bytes(args.output / "weights.bin",
                       sorted_buckets.tobytes() + sorted_weights.tobytes())

    # ---- stage 6: group bootstrap of the F1-optimal threshold (reporting only)
    checkpoint = load_checkpoint(args.state, "bootstrap", digest)
    if checkpoint is not None:
        boot = {k: v for k, v in checkpoint[1].items()
                if k not in ("config_digest", "saved_at_ns")}
        print("[bootstrap] resumed", flush=True)
    else:
        rng = np.random.default_rng(SEED)
        unique = np.unique(groups)
        index_by_group = {g: np.where(groups == g)[0] for g in unique}
        optimal = []
        for _ in range(BOOTSTRAP_ROUNDS):
            pick = rng.choice(unique, size=len(unique), replace=True)
            idx = np.concatenate([index_by_group[g] for g in pick])
            yb, sb = y[idx], oof_best[idx]
            if yb.min() == yb.max():
                continue
            gb = np.linspace(float(sb.min()), float(sb.max()), BOOTSTRAP_GRID)
            values = f1_curve(yb, sb, gb)
            optimal.append(float(gb[int(np.argmax(values))]))
        optimal = np.array(optimal)
        boot = {"mean": float(optimal.mean()), "median": float(np.median(optimal)),
                "p10": float(np.percentile(optimal, 10)),
                "p90": float(np.percentile(optimal, 90)),
                "n": int(len(optimal)), "rounds": BOOTSTRAP_ROUNDS,
                "grid_points": BOOTSTRAP_GRID,
                "rng": "numpy.default_rng", "rng_state": _rng_state(SEED),
                "data_order": "groups sorted by np.unique; resamples drawn with the task seed"}
        save_checkpoint(args.state, "bootstrap", digest, {"optimal": optimal}, boot)
        print("[bootstrap]", json.dumps({k: v for k, v in boot.items() if k != "rng_state"}), flush=True)

    # ---- stage 7: OOF diagnostics and export
    oof_report = diagnostics(y, oof_best, t_nat)
    oof_report["weighted_f1"] = weighted_f1(y, oof_best, t_nat, w_all)
    per_source = {}
    predicted = oof_best >= t_nat
    for source in sorted(set(sources)):
        mask = sources == source
        per_source[source] = {
            "n": int(mask.sum()),
            "accuracy": float((predicted[mask] == y[mask]).mean()),
            "positive_rate": float(y[mask].mean()),
        }
    holdout = {}
    for name, t in (("natural", t_nat), ("balanced", t_bal), ("prior_shift", t_shift)):
        d = diagnostics(y, oof_best, t)
        d["weighted_f1"] = weighted_f1(y, oof_best, t, w_all)
        holdout[name] = d

    meta = {
        "format": "ar12-sparse-hashed-linear-v1",
        "dimension": DIMENSION,
        "max_chars": MAX_CHARS,
        "weights": int(len(sorted_buckets)),
        "bias": float(b_final),
        "threshold": float(t_nat),
        "features": ("signed hashing (crc32, low 26 bits index, bit 30 sign) of word 1-5-grams, "
                     "character 2-8-grams of space-padded NFKC-casefold text (UTF-8 byte slices), "
                     "and UTF-8 byte 2-4-grams for non-ASCII text; sublinear tf; L2-normalised row"),
        "normalization": ("NFKC, casefold, zero-width/format-character removal, "
                          "Cyrillic/Greek homoglyph folding, whitespace collapse"),
        "pruning": {
            "mechanism": ("per-block top-K by training-only |NB log-count ratio| * log1p(document frequency); "
                          "union of the five blocks; merged matrix restricted to the union"),
            "blocks": list(BLOCK_NAMES),
            "K": selected_k,
            "K_grid": list(K_GRID),
            "selected_per_block": {name: int(min(selected_k, int((block_of_col == i).sum())))
                                   for i, name in enumerate(BLOCK_NAMES)},
            "selected_union": int(len(sorted_buckets)),
            "parent_active_buckets": 1231759,
            "stats_rows": "all 15 873 allowed rows for the final model; fold training rows for CV",
        },
        "nb_weighting": {
            "mechanism": "smoothed class-conditional log-count ratio, binarised presence, mean-centred over present features, zero for absent-in-both",
            "alpha": selected_alpha,
            "alpha_grid": list(ALPHA_GRID),
            "exported_weights": "w_j = w'_j * r_j on the raw (unweighted) feature space",
        },
        "training": {
            "seed": SEED,
            "campaign_seed": CAMPAIGN_SEED,
            "outer_seed": OUTER_SEED,
            "data": str(args.train),
            "data_sha256": data_digest,
            "rows_total": int(n),
            "rows_fit": int(n),
            "final_model": "trained on all 15 873 allowed rows; the 256 official evaluation rows are never used for fitting, CV or calibration",
            "alpha": selected_alpha,
            "K": selected_k,
            "C": selected_C,
            "alpha_grid": list(ALPHA_GRID),
            "k_grid": list(K_GRID),
            "c_grid": list(C_GRID),
            "lr": LR,
            "iterations": STEPS,
            "optimizer": "full-batch Adam (beta1=0.9, beta2=0.999, eps=1e-8)",
            "class_weight": "balanced",
            "validation": "parent frozen GroupKFold(5, shuffle=True, random_state=2184337686) on group_id",
            "cv": "alpha/K/C by pooled OOF natural-prior F1 at the smooth_argmax threshold",
            "threshold_source": "pooled out-of-fold scores only; official 256 evaluation rows never used",
        },
        "validation": {
            "cv": {key: value for key, value in results.items()},
            "selected_tag": selected_tag,
            "selected_alpha": selected_alpha,
            "selected_K": selected_k,
            "selected_C": selected_C,
            "threshold": t_nat,
            "oof": oof_report,
            "per_source_oof": per_source,
            "holdout": holdout,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    # write model.json first: measure_latency loads the deployed package
    atomic_write_json(args.output / "model.json", meta)
    atomic_write_json(args.output / "training-seed.json",
                      {"seed": SEED, "campaign_seed": CAMPAIGN_SEED, "threads": 1})

    # ---- stage 8: local predict-only latency on the campaign protocol sample
    latency = measure_latency(args.output, rows, texts, eval_path=args.eval)
    print("[latency]", json.dumps({k: v for k, v in latency.items() if k != "durations_ns"}), flush=True)
    atomic_write_json(args.output / "latency-local.json", latency)

    # ---- stage 9: post-freeze diagnostics on the 256 official evaluation rows
    checkpoint = load_checkpoint(args.state, "eval", digest)
    if checkpoint is not None:
        eval_diag = checkpoint[1]["diagnostics"]
        print("[eval] resumed", flush=True)
    else:
        eval_rows = [json.loads(line) for line in
                     args.eval.read_text(encoding="utf-8").splitlines() if line.strip()]
        eval_y = np.array([int(row["reference"]) for row in eval_rows], dtype=np.int64)
        lookup = {int(bucket): index for index, bucket in enumerate(sorted_buckets)}
        eval_scores = score_texts([row["input"] for row in eval_rows],
                                  sorted_weights.astype(np.float64), lookup, b_final)
        eval_diag = {}
        for name, t in (("natural", t_nat), ("balanced", t_bal), ("prior_shift", t_shift)):
            eval_diag[name] = diagnostics(eval_y, eval_scores, t)
            eval_diag[name]["n"] = int(len(eval_y))
        eval_grid = np.linspace(float(eval_scores.min()), float(eval_scores.max()), THRESHOLD_GRID)
        eval_t, eval_best = smooth_argmax(eval_y, eval_scores, class_weights(eval_y),
                                          eval_grid, SMOOTH_FRACTION)
        eval_diag["eval_optimal"] = {"threshold": eval_t, "f1": eval_best,
                                     "diagnostics": diagnostics(eval_y, eval_scores, eval_t)}
        save_checkpoint(args.state, "eval", digest,
                        {"scores_eval": eval_scores, "y_eval": eval_y},
                        {"rows": int(len(eval_y)), "positive": int(eval_y.sum()),
                         "diagnostics": eval_diag,
                         "note": "post-freeze only; the model and threshold were frozen before this stage"})
        print("[eval]", json.dumps(eval_diag, ensure_ascii=False), flush=True)

    meta["validation"]["official_train_evaluation"] = eval_diag["natural"]
    meta["validation"]["official_train_evaluation_balanced"] = eval_diag["balanced"]
    meta["validation"]["official_train_evaluation_prior_shift"] = eval_diag["prior_shift"]
    meta["validation"]["official_train_evaluation_optimal"] = eval_diag["eval_optimal"]
    meta["calibration"] = {
        "holdout": holdout,
        "bootstrap_optimal_threshold": boot,
        "official_eval_diagnostics": eval_diag,
    }
    atomic_write_json(args.output / "model.json", meta)

    atomic_write_json(args.output / "training-report.json", {
        "config": config, "config_digest": digest,
        "cv": {key: value for key, value in results.items()},
        "selected_tag": selected_tag,
        "selected_alpha": selected_alpha, "selected_K": selected_k, "selected_C": selected_C,
        "threshold": t_nat,
        "oof": oof_report, "per_source_oof": per_source,
        "holdout": holdout,
        "official_train_evaluation": eval_diag,
        "latency": latency,
        "weights_sha256": hashlib.sha256((args.output / "weights.bin").read_bytes()).hexdigest(),
        "solve_sha256": hashlib.sha256((args.output / "solve.py").read_bytes()).hexdigest(),
    })
    print(f"[export] weights={len(sorted_buckets)} bytes={sorted_buckets.nbytes + sorted_weights.nbytes}", flush=True)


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


def measure_latency(output: Path, rows: list[dict], texts: list[str],
                    eval_path: Path | None = None) -> dict:
    """Local predict-only timing on the campaign's 5+100 protocol sample."""
    sys.path.insert(0, str(output))
    import solve  # local candidate module

    predict = solve.load_classifier(output / "model.json", output / "weights.bin")
    rng = np.random.default_rng(42)
    warm_lengths = rng.integers(75, 173, size=5)
    for length in warm_lengths:
        predict(_synthetic_text(int(length)))

    eval_rows = None
    eval_texts = None
    if eval_path is not None and eval_path.exists():
        eval_rows = [json.loads(line) for line in
                     eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        eval_texts = [row["input"] for row in eval_rows]
    if eval_rows is not None and len(eval_rows) >= 100:
        population_rows = eval_rows
        population_texts = eval_texts
        population = "official train-eval 256"
    else:
        population_rows = rows
        population_texts = texts
        population = f"full train {len(rows)}"

    ids = [row["id"] for row in population_rows]
    sorted_positions = sorted(range(len(population_rows)), key=lambda i: ids[i])
    rng = np.random.default_rng(42)
    sample_positions = rng.choice(len(population_rows), size=100, replace=False)
    durations = []
    for position in sample_positions:
        index = sorted_positions[int(position)]
        text = population_texts[index]
        start = time.perf_counter_ns()
        predict(text)
        durations.append(time.perf_counter_ns() - start)

    durations_np = np.array(durations, dtype=np.int64)
    ordered = np.sort(durations_np)
    p99 = float(ordered[int(math.ceil(0.99 * len(ordered))) - 1]) / 1e6
    return {
        "population": population,
        "warmup_calls": 5,
        "warmup_lengths": [int(v) for v in warm_lengths],
        "measurement_calls": 100,
        "sample_seed": 42,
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
