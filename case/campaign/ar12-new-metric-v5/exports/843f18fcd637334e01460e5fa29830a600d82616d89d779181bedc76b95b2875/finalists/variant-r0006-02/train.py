"""Calibrate script-profile x length AR-12 decision thresholds on the parent's OOF scores.

Candidate variant-r0006-02 (parent variant-r0005-01, public 0.97455).

The parent's trained weights, feature pipeline and bias are kept byte-identical;
only the decision rule changes.  The parent compares the score with one of four
thresholds selected from the length of the normalised text.  This candidate
replaces that table with a smoothed table over the script profile of the
normalised text (does it contain any non-ASCII character?) and the same length
buckets, and shrinks every cell threshold toward the global threshold by its
row count.

Threshold selection uses the parent's calibration procedure, applied to each
(script, length) cell:

1. reconstruct the parent's group-disjoint validation scores.  The weights were
   fitted on all 15 873 allowed rows with ``GroupKFold(5, shuffle=True,
   random_state=2184337686)``; every row is scored by a fold model that never
   saw its ``group_id``, so the pooled out-of-fold (OOF) vector is a
   group-disjoint validation set;
2. for each cell, maximise the unweighted F1 curve after a 10 % moving-average
   smoothing over a 2 001-point grid spanning that cell's OOF score range (the
   same ``smooth_argmax`` rule the parent used);
3. shrink the selected cell threshold toward the global threshold with weight
   ``n_b / (n_b + SHRINK_K)``, where ``SHRINK_K = 250`` is a fixed prior worth
   about one smallest-cell of observations (the smallest cell has 304 rows);
4. evaluate the cell rule against the parent's frozen length rule and against
   the global rule with a nested 5-fold check (thresholds selected on four
   folds, applied to the fifth) and a paired group bootstrap;
5. freeze the thresholds in ``model.json``, then (and only then) read the 256
   official evaluation rows for post-freeze diagnostics.

The 256 official evaluation rows are never used for fitting, CV, threshold
selection or any other decision.

Every stage is checkpointed under ``--state`` and skipped on resume; each
checkpoint is keyed by a digest of the data, the frozen weights, the candidate
``solve.py`` and the calibration configuration.  The model is frozen, so there
is no optimizer/scheduler state; the checkpoints hold the OOF reconstruction,
the cell definitions, the thresholds, the nested and bootstrap results, the
frozen ``model.json`` digest and the post-freeze eval scores.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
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
import sklearn

SEED = 1506704050
CAMPAIGN_SEED = 42
N_FOLDS = 5
GRID_POINTS = 2001
SMOOTH_FRACTION = 0.10
BOOTSTRAP_ROUNDS = 1000
BOOTSTRAP_GRID = 401
SHRINK_K = 250.0
PARENT_TAG = "nb-a3-C50"
PARENT_THRESHOLD = -0.23518484386186067
SHORT_MAX = 49
MEDIUM_MAX = 200

CELL_NAMES = ("ascii_short", "ascii_medium", "ascii_long",
              "nonascii_short", "nonascii_medium", "nonascii_long")
BUCKET_NAMES = ("global",) + CELL_NAMES
GLOBAL = 0
ASCII_SHORT, ASCII_MEDIUM, ASCII_LONG = 1, 2, 3
NONASCII_SHORT, NONASCII_MEDIUM, NONASCII_LONG = 4, 5, 6

PARENT_LENGTH_THRESHOLDS = {
    "short": -0.517749661186647,
    "medium": -0.1207208085490219,
    "long": -0.20288243999823052,
}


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


# ---------------------------------------------------------------------- metrics

def f1_bool(y: np.ndarray, predicted: np.ndarray) -> float:
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def weighted_f1_bool(y: np.ndarray, predicted: np.ndarray, weights: np.ndarray) -> float:
    tp = float(np.sum(weights * (predicted & (y == 1))))
    fp = float(np.sum(weights * (predicted & (y == 0))))
    fn = float(np.sum(weights * (~predicted & (y == 1))))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def diagnostics(y: np.ndarray, predicted: np.ndarray) -> dict:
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


def f1_curve(y: np.ndarray, scores: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Vectorised unweighted F1 for every threshold in ``grid``."""
    predicted = scores[None, :] >= grid[:, None]
    positive = y == 1
    tp = np.sum(predicted & positive[None, :], axis=1)
    fp = np.sum(predicted & ~positive[None, :], axis=1)
    npos = int(positive.sum())
    denom = tp + fp + npos
    return np.where(denom > 0, 2.0 * tp / denom, 0.0)


def smooth_argmax_fast(y: np.ndarray, scores: np.ndarray, grid: np.ndarray,
                       fraction: float) -> tuple[float, float]:
    """Same rule as the parent: max of the smoothed F1 curve on the grid."""
    values = f1_curve(y, scores, grid)
    width = max(3, int(len(grid) * fraction) | 1)
    smooth = np.convolve(values, np.ones(width) / width, mode="same")
    index = int(np.argmax(smooth))
    return float(grid[index]), float(values[index])


def smooth_argmax(y: np.ndarray, scores: np.ndarray, grid_points: int = GRID_POINTS,
                  fraction: float = SMOOTH_FRACTION) -> tuple[float, float]:
    grid = np.linspace(float(scores.min()), float(scores.max()), grid_points)
    return smooth_argmax_fast(y, scores, grid, fraction)


# ------------------------------------------------------------------------ cells

def cell_codes(lengths: np.ndarray, is_ascii: np.ndarray) -> np.ndarray:
    """0 = global (empty), 1-3 = ASCII short/medium/long, 4-6 = non-ASCII."""
    codes = np.full(len(lengths), NONASCII_LONG, dtype=np.int8)
    codes[lengths <= MEDIUM_MAX] = NONASCII_MEDIUM
    codes[lengths <= SHORT_MAX] = NONASCII_SHORT
    ascii_mask = is_ascii
    codes[ascii_mask] = ASCII_LONG
    codes[ascii_mask & (lengths <= MEDIUM_MAX)] = ASCII_MEDIUM
    codes[ascii_mask & (lengths <= SHORT_MAX)] = ASCII_SHORT
    codes[lengths == 0] = GLOBAL
    return codes


def threshold_array(thresholds: dict) -> np.ndarray:
    return np.array([thresholds[name] for name in BUCKET_NAMES], dtype=np.float64)


def rule_predictions(scores: np.ndarray, codes: np.ndarray, thresholds: dict) -> np.ndarray:
    return scores >= threshold_array(thresholds)[codes]


def length_codes(lengths: np.ndarray) -> np.ndarray:
    codes = np.full(len(lengths), 3, dtype=np.int8)  # long
    codes[lengths <= MEDIUM_MAX] = 2
    codes[lengths <= SHORT_MAX] = 1
    codes[lengths == 0] = 0
    return codes


def length_predictions(scores: np.ndarray, lcodes: np.ndarray, thresholds: dict) -> np.ndarray:
    table = np.array([thresholds["global"], thresholds["short"],
                      thresholds["medium"], thresholds["long"]], dtype=np.float64)
    return scores >= table[lcodes]


def select_thresholds(y: np.ndarray, scores: np.ndarray, codes: np.ndarray,
                      mask: np.ndarray, shrink_k: float = SHRINK_K,
                      grid_points: int = GRID_POINTS,
                      fraction: float = SMOOTH_FRACTION) -> tuple[dict, dict]:
    """Select the global and per-cell thresholds on the rows in ``mask``."""
    ys, ss, cs = y[mask], scores[mask], codes[mask]
    if len(ys) == 0:
        raise ValueError("empty threshold-selection set")
    t_global, curve_global = smooth_argmax(ys, ss, grid_points=grid_points,
                                           fraction=fraction)
    thresholds = {"global": t_global}
    details = {
        "global": {"threshold": t_global, "curve_max": curve_global,
                   "n": int(len(ys)), "positives": int(ys.sum())},
    }
    for name, code in zip(CELL_NAMES, (ASCII_SHORT, ASCII_MEDIUM, ASCII_LONG,
                                       NONASCII_SHORT, NONASCII_MEDIUM, NONASCII_LONG)):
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


# -------------------------------------------------------------------- scoring

def load_weight_table(model_path: Path, weights_path: Path) -> tuple[dict[int, float], float]:
    meta = json.loads(model_path.read_text(encoding="utf-8"))
    count = int(meta["weights"])
    indices = array("i")
    values = array("f")
    with weights_path.open("rb") as handle:
        indices.fromfile(handle, count)
        values.fromfile(handle, count)
    return dict(zip(indices, values)), float(meta["bias"])


def score_texts(texts: list[str], table: dict[int, float], bias: float,
                feature_counts) -> np.ndarray:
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
            weight = table.get(bucket)
            if weight is not None:
                score += weight * value
        scores[position] = score / math.sqrt(squared) + bias if squared > 0.0 else bias
    return scores


# ---------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("/workspace/data/train.jsonl"))
    parser.add_argument("--eval", type=Path, default=Path("/workspace/data/evaluation.arena.jsonl"))
    parser.add_argument("--parent", type=Path, required=True,
                        help="parent candidate directory (model.json, weights.bin, solve.py)")
    parser.add_argument("--parent-state", type=Path, required=True,
                        help="weights training-state directory (data.npz, cv-nb-a3-C50-*.npz)")
    parser.add_argument("--parent-oof", type=Path, default=None,
                        help="optional parent oof.npz for a cross-check")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.state.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)

    data_bytes = args.train.read_bytes()
    data_digest = hashlib.sha256(data_bytes).hexdigest()
    weights_digest = hashlib.sha256((args.parent / "weights.bin").read_bytes()).hexdigest()
    parent_solve_digest = hashlib.sha256((args.parent / "solve.py").read_bytes()).hexdigest()
    candidate_solve_digest = hashlib.sha256(
        (Path(__file__).resolve().parent / "solve.py").read_bytes()).hexdigest()
    parent_meta = json.loads((args.parent / "model.json").read_text(encoding="utf-8"))
    parent_bias = float(parent_meta["bias"])
    parent_weights = int(parent_meta["weights"])
    assert abs(float(parent_meta["thresholds"]["global"]) - PARENT_THRESHOLD) < 1e-15, \
        "unexpected parent global threshold"
    assert parent_meta["thresholds"]["short"] == PARENT_LENGTH_THRESHOLDS["short"]
    assert parent_meta["thresholds"]["medium"] == PARENT_LENGTH_THRESHOLDS["medium"]
    assert parent_meta["thresholds"]["long"] == PARENT_LENGTH_THRESHOLDS["long"]

    oof_inputs = {}
    for k in range(N_FOLDS):
        oof_inputs[f"cv-{PARENT_TAG}-{k}"] = hashlib.sha256(
            (args.parent_state / f"cv-{PARENT_TAG}-{k}.npz").read_bytes()).hexdigest()
    oof_inputs["data"] = hashlib.sha256(
        (args.parent_state / "data.npz").read_bytes()).hexdigest()

    config = {
        "candidate": "variant-r0006-02",
        "parent": "variant-r0005-01",
        "seed": SEED, "campaign_seed": CAMPAIGN_SEED,
        "n_folds": N_FOLDS, "grid_points": GRID_POINTS,
        "smooth_fraction": SMOOTH_FRACTION,
        "bootstrap_rounds": BOOTSTRAP_ROUNDS, "bootstrap_grid": BOOTSTRAP_GRID,
        "shrink_k": SHRINK_K,
        "parent_tag": PARENT_TAG, "parent_threshold": PARENT_THRESHOLD,
        "parent_length_thresholds": PARENT_LENGTH_THRESHOLDS,
        "cells": {
            "ascii_short": {"ascii": True, "length": [1, SHORT_MAX]},
            "ascii_medium": {"ascii": True, "length": [SHORT_MAX + 1, MEDIUM_MAX]},
            "ascii_long": {"ascii": True, "length": [MEDIUM_MAX + 1, None]},
            "nonascii_short": {"ascii": False, "length": [1, SHORT_MAX]},
            "nonascii_medium": {"ascii": False, "length": [SHORT_MAX + 1, MEDIUM_MAX]},
            "nonascii_long": {"ascii": False, "length": [MEDIUM_MAX + 1, None]},
            "global": {"length": [0, 0]},
        },
        "data_sha256": data_digest, "weights_sha256": weights_digest,
        "parent_solve_sha256": parent_solve_digest,
        "candidate_solve_sha256": candidate_solve_digest,
        "oof_inputs": oof_inputs,
    }
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    print("config digest", digest, flush=True)
    print("weights sha256", weights_digest, flush=True)
    print("parent solve sha256", parent_solve_digest,
          "candidate solve sha256", candidate_solve_digest, flush=True)

    rows = [json.loads(line) for line in data_bytes.decode("utf-8").splitlines() if line.strip()]
    y = np.array([row["label"] for row in rows], dtype=np.int64)
    groups = np.array([row["group_id"] for row in rows])
    n = len(y)
    prior = float(y.mean())
    prior_log_odds = math.log(prior / (1.0 - prior))
    print(f"rows={n} positives={int(y.sum())} prior={prior:.6f} "
          f"log_odds={prior_log_odds:.6f}", flush=True)

    # ---- stage 0: frozen weight checkpoint (byte-identical to the parent)
    weights_checkpoint = args.state / "frozen-weights.bin"
    if not weights_checkpoint.exists() or \
            hashlib.sha256(weights_checkpoint.read_bytes()).hexdigest() != weights_digest:
        atomic_write_bytes(weights_checkpoint, (args.parent / "weights.bin").read_bytes())
    atomic_write_json(args.state / "frozen-weights.json", {
        "source": str(args.parent / "weights.bin"),
        "sha256": weights_digest, "bytes": weights_checkpoint.stat().st_size,
        "weights": parent_weights, "bias": parent_bias,
        "note": "frozen parent weights; no optimizer/scheduler state exists because the "
                "candidate does not retrain",
    })

    # ---- stage 1: pooled group-disjoint OOF scores, normalised lengths and script cells
    checkpoint = load_checkpoint(args.state, "oof", digest)
    if checkpoint is not None:
        oof = checkpoint[0]["oof"].astype(np.float64)
        fold_id = checkpoint[0]["fold_id"].astype(np.int64)
        lengths = checkpoint[0]["lengths"].astype(np.int64)
        is_ascii = checkpoint[0]["is_ascii"].astype(bool)
        codes = checkpoint[0]["codes"].astype(np.int8)
        print(f"[oof] resumed: rows={len(oof)}", flush=True)
    else:
        with np.load(args.parent_state / "data.npz") as archive:
            fold_id = archive["fold_id"].astype(np.int64)
            state_y = archive["y"].astype(np.int64)
        assert np.array_equal(state_y, y), "parent state labels do not match train.jsonl"
        oof = np.full(n, np.nan, dtype=np.float64)
        for k in range(N_FOLDS):
            with np.load(args.parent_state / f"cv-{PARENT_TAG}-{k}.npz") as archive:
                scores = archive["scores"].astype(np.float64)
                va = archive["va"].astype(np.int64)
            assert np.array_equal(fold_id[va], np.full(len(va), k, dtype=np.int64)), \
                f"fold {k}: validation rows are not the fold's held-out rows"
            oof[va] = scores
        assert not np.isnan(oof).any(), "OOF vector has uncovered rows"
        if args.parent_oof is not None and args.parent_oof.exists():
            with np.load(args.parent_oof) as archive:
                parent_oof = archive["oof"].astype(np.float64)
                parent_fold = archive["fold_id"].astype(np.int64)
            assert np.array_equal(parent_fold, fold_id), "parent oof fold_id mismatch"
            assert float(np.max(np.abs(parent_oof - oof))) == 0.0, "parent oof scores mismatch"
            print("[oof] cross-check against parent oof.npz: exact match", flush=True)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import solve  # candidate feature extractor (verified identical to the parent)
        normed = [solve.normalize(row["input"]) for row in rows]
        lengths = np.array([len(value) for value in normed], dtype=np.int64)
        is_ascii = np.array([value.isascii() for value in normed], dtype=bool)
        codes = cell_codes(lengths, is_ascii)
        save_checkpoint(args.state, "oof", digest,
                        {"oof": oof, "fold_id": fold_id, "lengths": lengths,
                         "is_ascii": is_ascii, "codes": codes},
                        {"rows": int(n), "folds": N_FOLDS,
                         "source": "parent cv-nb-a3-C50-*.npz validation scores",
                         "group_disjoint": "each row scored by a model that never saw its group_id",
                         "lengths": "len(solve.normalize(input)) in Unicode characters",
                         "script_profile": "solve.normalize(input).isascii()",
                         "cell_counts": {name: int((codes == code).sum())
                                         for code, name in enumerate(BUCKET_NAMES)}})
        print(f"[oof] reconstructed {n} scores from {N_FOLDS} folds", flush=True)

    cell_counts = {name: int((codes == code).sum()) for code, name in enumerate(BUCKET_NAMES)}
    cell_positives = {name: int(y[codes == code].sum()) for code, name in enumerate(BUCKET_NAMES)}
    print("[cells]", cell_counts, cell_positives, flush=True)

    # ---- stage 2: thresholds on the pooled OOF (no official eval rows)
    checkpoint = load_checkpoint(args.state, "thresholds", digest)
    if checkpoint is not None:
        meta = checkpoint[1]
        thresholds = {name: float(meta["thresholds"][name]) for name in BUCKET_NAMES}
        threshold_details = meta["details"]
        print(f"[thresholds] resumed: {thresholds}", flush=True)
    else:
        thresholds, threshold_details = select_thresholds(y, oof, codes,
                                                          np.ones(n, dtype=bool))
        assert abs(thresholds["global"] - PARENT_THRESHOLD) < 1e-12, \
            "recomputed global threshold does not reproduce the parent"
        save_checkpoint(args.state, "thresholds", digest,
                        {"thresholds": threshold_array(thresholds)},
                        {"thresholds": thresholds, "details": threshold_details,
                         "procedure": "per-cell smooth_argmax(10% moving average) on unweighted "
                                      "F1, 2001-point grid over each cell's OOF score range, "
                                      "then shrink t_cell = w*t_opt + (1-w)*t_global with "
                                      "w = n_cell/(n_cell + 250)",
                         "source": "pooled out-of-fold group-disjoint scores only; "
                                   "official 256 rows never used",
                         "global_reproduces_parent": True})
        print(f"[thresholds] {thresholds}", flush=True)

    # ---- stage 3: in-sample OOF diagnostics for every rule
    checkpoint = load_checkpoint(args.state, "holdout", digest)
    if checkpoint is not None:
        holdout = {k: v for k, v in checkpoint[1].items()
                   if k not in ("config_digest", "saved_at_ns")}
        print("[holdout] resumed", flush=True)
    else:
        lcodes = length_codes(lengths)
        parent_thresholds = {"global": thresholds["global"],
                             "short": PARENT_LENGTH_THRESHOLDS["short"],
                             "medium": PARENT_LENGTH_THRESHOLDS["medium"],
                             "long": PARENT_LENGTH_THRESHOLDS["long"]}
        pred_cell = rule_predictions(oof, codes, thresholds)
        pred_global = oof >= thresholds["global"]
        pred_parent = length_predictions(oof, lcodes, parent_thresholds)
        w_bal = np.where(y == 1, 0.5 / int((y == 1).sum()), 0.5 / int((y == 0).sum()))
        holdout = {
            "cell_rule": diagnostics(y, pred_cell),
            "global_threshold": diagnostics(y, pred_global),
            "parent_length_rule": diagnostics(y, pred_parent),
            "per_cell": {},
            "flips_vs_parent": {},
            "flips_vs_global": {},
            "per_source_oof": {},
        }
        for name, pred in (("cell_rule", pred_cell), ("global_threshold", pred_global),
                           ("parent_length_rule", pred_parent)):
            holdout[name]["weighted_f1"] = weighted_f1_bool(y, pred, w_bal)
        for code, name in enumerate(BUCKET_NAMES):
            mask = codes == code
            if not mask.any():
                continue
            holdout["per_cell"][name] = {
                "n": int(mask.sum()), "positives": int(y[mask].sum()),
                "cell_rule": diagnostics(y[mask], pred_cell[mask]),
                "global_threshold": diagnostics(y[mask], pred_global[mask]),
                "parent_length_rule": diagnostics(y[mask], pred_parent[mask]),
            }
        for tag, other in (("flips_vs_parent", pred_parent), ("flips_vs_global", pred_global)):
            for code, name in enumerate(BUCKET_NAMES):
                mask = codes == code
                changed = mask & (pred_cell != other)
                holdout[tag][name] = {
                    "n_changed": int(changed.sum()),
                    "block_to_pass": int(np.sum(changed & other & ~pred_cell)),
                    "pass_to_block": int(np.sum(changed & ~other & pred_cell)),
                    "block_to_pass_labels": np.bincount(
                        y[changed & other & ~pred_cell], minlength=2).tolist(),
                    "pass_to_block_labels": np.bincount(
                        y[changed & ~other & pred_cell], minlength=2).tolist(),
                }
        sources = np.array([row["source_dataset"] for row in rows])
        for source in sorted(set(sources)):
            mask = sources == source
            holdout["per_source_oof"][source] = {
                "n": int(mask.sum()),
                "accuracy_cell_rule": float((pred_cell[mask] == y[mask]).mean()),
                "accuracy_parent_length_rule": float((pred_parent[mask] == y[mask]).mean()),
                "accuracy_global_threshold": float((pred_global[mask] == y[mask]).mean()),
                "positive_rate": float(y[mask].mean()),
            }
        save_checkpoint(args.state, "holdout", digest, {"unused": np.array([0])}, holdout)
        print("[holdout]", json.dumps({k: holdout[k] for k in
                                       ("cell_rule", "global_threshold", "parent_length_rule")},
                                      ensure_ascii=False), flush=True)

    # ---- stage 4: nested 5-fold check
    checkpoint = load_checkpoint(args.state, "nested", digest)
    if checkpoint is not None:
        nested = {k: v for k, v in checkpoint[1].items()
                  if k not in ("config_digest", "saved_at_ns")}
        print("[nested] resumed", flush=True)
    else:
        lcodes = length_codes(lengths)
        folds = []
        pooled_cell = np.zeros(n, dtype=bool)
        pooled_global = np.zeros(n, dtype=bool)
        pooled_length = np.zeros(n, dtype=bool)
        pooled_parent = np.zeros(n, dtype=bool)
        for k in range(N_FOLDS):
            tr = fold_id != k
            te = fold_id == k
            fold_thresholds, fold_details = select_thresholds(y, oof, codes, tr)
            length_thresholds, _ = select_length_thresholds(y, oof, lengths, tr)
            pred_c = rule_predictions(oof[te], codes[te], fold_thresholds)
            pred_g = oof[te] >= fold_thresholds["global"]
            pred_l = length_predictions(oof[te], lcodes[te], length_thresholds)
            pred_p = length_predictions(oof[te], lcodes[te], {
                "global": fold_thresholds["global"],
                "short": PARENT_LENGTH_THRESHOLDS["short"],
                "medium": PARENT_LENGTH_THRESHOLDS["medium"],
                "long": PARENT_LENGTH_THRESHOLDS["long"],
            })
            pooled_cell[te] = pred_c
            pooled_global[te] = pred_g
            pooled_length[te] = pred_l
            pooled_parent[te] = pred_p
            fold = {
                "fold": k, "n_test": int(te.sum()),
                "thresholds": fold_thresholds,
                "length_thresholds": length_thresholds,
                "cell_rule": diagnostics(y[te], pred_c),
                "global_threshold": diagnostics(y[te], pred_g),
                "length_rule_nested": diagnostics(y[te], pred_l),
                "parent_frozen_length": diagnostics(y[te], pred_p),
                "per_cell": {},
            }
            for code, name in enumerate(BUCKET_NAMES):
                mask = te & (codes == code)
                if not mask.any():
                    continue
                fold["per_cell"][name] = {
                    "n": int(mask.sum()),
                    "cell_rule": diagnostics(y[mask], pred_c[codes[te] == code]),
                    "global_threshold": diagnostics(y[mask], pred_g[codes[te] == code]),
                }
            folds.append(fold)
        diffs_length = np.array([f["cell_rule"]["f1"] - f["length_rule_nested"]["f1"]
                                 for f in folds])
        diffs_global = np.array([f["cell_rule"]["f1"] - f["global_threshold"]["f1"]
                                 for f in folds])
        diffs_parent = np.array([f["cell_rule"]["f1"] - f["parent_frozen_length"]["f1"]
                                 for f in folds])
        nested = {
            "folds": folds,
            "pooled": {
                "cell_rule": diagnostics(y, pooled_cell),
                "global_threshold": diagnostics(y, pooled_global),
                "length_rule_nested": diagnostics(y, pooled_length),
                "parent_frozen_length": diagnostics(y, pooled_parent),
            },
            "mean_diff_vs_nested_length": float(diffs_length.mean()),
            "se_diff_vs_nested_length": float(diffs_length.std(ddof=1) / math.sqrt(len(diffs_length))),
            "wins_vs_nested_length": int((diffs_length > 0).sum()),
            "mean_diff_vs_nested_global": float(diffs_global.mean()),
            "se_diff_vs_nested_global": float(diffs_global.std(ddof=1) / math.sqrt(len(diffs_global))),
            "wins_vs_nested_global": int((diffs_global > 0).sum()),
            "mean_diff_vs_parent_frozen": float(diffs_parent.mean()),
            "se_diff_vs_parent_frozen": float(diffs_parent.std(ddof=1) / math.sqrt(len(diffs_parent))),
            "wins_vs_parent_frozen": int((diffs_parent > 0).sum()),
            "procedure": "for each fold: select global, per-length and per-(script,length) "
                         "thresholds on the other four folds with the same smooth_argmax/shrink "
                         "rule, apply to the held-out fold",
        }
        save_checkpoint(args.state, "nested", digest, {"unused": np.array([0])}, nested)
        print("[nested] pooled", json.dumps(nested["pooled"], ensure_ascii=False), flush=True)
        print(f"[nested] vs nested length {nested['mean_diff_vs_nested_length']:+.6f} "
              f"(SE {nested['se_diff_vs_nested_length']:.6f}) wins "
              f"{nested['wins_vs_nested_length']}/{N_FOLDS}; vs nested global "
              f"{nested['mean_diff_vs_nested_global']:+.6f}", flush=True)

    # ---- stage 5: paired group bootstrap and per-cell threshold stability
    checkpoint = load_checkpoint(args.state, "bootstrap", digest)
    if checkpoint is not None:
        boot = {k: v for k, v in checkpoint[1].items()
                if k not in ("config_digest", "saved_at_ns")}
        print("[bootstrap] resumed", flush=True)
    else:
        rng = np.random.default_rng(SEED)
        unique = np.unique(groups)
        index_by_group = {g: np.where(groups == g)[0] for g in unique}
        lcodes = length_codes(lengths)
        pred_cell = rule_predictions(oof, codes, thresholds)
        pred_parent = length_predictions(oof, lcodes, {
            "global": thresholds["global"],
            "short": PARENT_LENGTH_THRESHOLDS["short"],
            "medium": PARENT_LENGTH_THRESHOLDS["medium"],
            "long": PARENT_LENGTH_THRESHOLDS["long"],
        })
        pred_global = oof >= thresholds["global"]
        diffs_parent, diffs_global = [], []
        selected = {name: [] for name in CELL_NAMES}
        selected_global = []
        for _ in range(BOOTSTRAP_ROUNDS):
            pick = rng.choice(unique, size=len(unique), replace=True)
            idx = np.concatenate([index_by_group[g] for g in pick])
            yb, sb, cb = y[idx], oof[idx], codes[idx]
            if yb.min() == yb.max():
                continue
            diffs_parent.append(f1_bool(yb, pred_cell[idx]) - f1_bool(yb, pred_parent[idx]))
            diffs_global.append(f1_bool(yb, pred_cell[idx]) - f1_bool(yb, pred_global[idx]))
            gb = np.linspace(float(sb.min()), float(sb.max()), BOOTSTRAP_GRID)
            t_g, _ = smooth_argmax_fast(yb, sb, gb, SMOOTH_FRACTION)
            selected_global.append(t_g)
            for name, code in zip(CELL_NAMES, (ASCII_SHORT, ASCII_MEDIUM, ASCII_LONG,
                                               NONASCII_SHORT, NONASCII_MEDIUM,
                                               NONASCII_LONG)):
                mask = cb == code
                n_cell = int(mask.sum())
                if n_cell < 10 or yb[mask].min() == yb[mask].max():
                    continue
                cg = np.linspace(float(sb[mask].min()), float(sb[mask].max()), BOOTSTRAP_GRID)
                t_opt, _ = smooth_argmax_fast(yb[mask], sb[mask], cg, SMOOTH_FRACTION)
                w = n_cell / (n_cell + SHRINK_K)
                selected[name].append(w * t_opt + (1.0 - w) * t_g)
        diffs_parent = np.array(diffs_parent)
        diffs_global = np.array(diffs_global)
        boot = {
            "paired_diff_cell_minus_parent": {
                "mean": float(diffs_parent.mean()), "median": float(np.median(diffs_parent)),
                "p10": float(np.percentile(diffs_parent, 10)),
                "p90": float(np.percentile(diffs_parent, 90)),
                "fraction_positive": float((diffs_parent > 0).mean()),
                "n": int(len(diffs_parent)),
            },
            "paired_diff_cell_minus_global": {
                "mean": float(diffs_global.mean()), "median": float(np.median(diffs_global)),
                "p10": float(np.percentile(diffs_global, 10)),
                "p90": float(np.percentile(diffs_global, 90)),
                "fraction_positive": float((diffs_global > 0).mean()),
                "n": int(len(diffs_global)),
            },
            "threshold_stability": {
                name: {"mean": float(np.mean(values)), "median": float(np.median(values)),
                       "p10": float(np.percentile(values, 10)),
                       "p90": float(np.percentile(values, 90)), "n": int(len(values))}
                for name, values in selected.items() if values
            },
            "global_threshold_stability": {
                "mean": float(np.mean(selected_global)),
                "median": float(np.median(selected_global)),
                "p10": float(np.percentile(selected_global, 10)),
                "p90": float(np.percentile(selected_global, 90)),
                "n": int(len(selected_global)),
            },
            "rounds": BOOTSTRAP_ROUNDS, "grid_points": BOOTSTRAP_GRID,
            "rng": "numpy.default_rng", "rng_state": _rng_state(SEED),
            "data_order": "groups sorted by np.unique; resamples drawn with the task seed",
        }
        save_checkpoint(args.state, "bootstrap", digest, {"unused": np.array([0])}, boot)
        print("[bootstrap]", json.dumps({k: v for k, v in boot.items()
                                         if k not in ("rng_state",)}, ensure_ascii=False),
              flush=True)

    # ---- stage 6: freeze model.json before any official eval row is read
    checkpoint = load_checkpoint(args.state, "freeze", digest)
    if checkpoint is not None:
        frozen = {k: v for k, v in checkpoint[1].items()
                  if k not in ("config_digest", "saved_at_ns")}
        print("[freeze] resumed: model.json sha256", frozen["model_sha256"], flush=True)
    else:
        meta = json.loads((args.parent / "model.json").read_text(encoding="utf-8"))
        meta.pop("threshold", None)
        meta["decision_rule"] = ("script-profile (ASCII vs non-ASCII) x length-bucketed "
                                 "thresholds on the normalised text, shrunk toward the "
                                 "global threshold")
        meta["thresholds"] = {name: float(thresholds[name]) for name in BUCKET_NAMES}
        meta["threshold_buckets"] = {
            "length": "len(solve.normalize(input)) in Unicode characters, truncated to max_chars",
            "script": "solve.normalize(input).isascii()",
            "ascii_short": "pure ASCII, 1 <= length <= 49",
            "ascii_medium": "pure ASCII, 50 <= length <= 200",
            "ascii_long": "pure ASCII, length > 200",
            "nonascii_short": "contains a non-ASCII character, 1 <= length <= 49",
            "nonascii_medium": "contains a non-ASCII character, 50 <= length <= 200",
            "nonascii_long": "contains a non-ASCII character, length > 200",
            "global": "length == 0 (empty normalised text) fallback",
        }
        meta["parent"] = {
            "candidate": "variant-r0005-01",
            "public_score": 0.9745508982035929,
            "weights_sha256": weights_digest,
            "solve_sha256": parent_solve_digest,
            "length_thresholds": dict(PARENT_LENGTH_THRESHOLDS),
            "global_threshold": PARENT_THRESHOLD,
        }
        meta["training"]["threshold_source"] = (
            "per-cell smooth_argmax(10% moving average) on unweighted F1 over the parent's "
            "pooled out-of-fold group-disjoint scores, natural class prior, shrunk toward the "
            "global threshold with weight n_cell/(n_cell + 250); the global threshold is the "
            "same procedure on all rows and is the empty-text fallback; official 256 "
            "evaluation rows never used for selection"
        )
        meta["training"]["calibration"] = {
            "seed": SEED,
            "campaign_seed": CAMPAIGN_SEED,
            "procedure": "smooth_argmax(10% moving average) on unweighted F1, 2001-point grid "
                         "over each cell's OOF score range, then t_cell = w*t_opt + "
                         "(1-w)*t_global with w = n_cell/(n_cell + 250)",
            "shrink_k": SHRINK_K,
            "holdout": "pooled out-of-fold scores of the parent's 5-fold GroupKFold(seed "
                       "2184337686); each row scored by a fold model that never saw its group_id",
            "prior": prior,
            "prior_log_odds": prior_log_odds,
            "thresholds": {name: float(thresholds[name]) for name in BUCKET_NAMES},
            "threshold_details": threshold_details,
            "parent_length_thresholds": dict(PARENT_LENGTH_THRESHOLDS),
            "parent_threshold": PARENT_THRESHOLD,
            "weights_sha256": weights_digest,
            "parent_solve_sha256": parent_solve_digest,
            "candidate_solve_sha256": candidate_solve_digest,
            "note": "weights, bias and feature extraction are byte-identical to the parent; "
                    "only the threshold lookup changed",
        }
        meta["validation"] = {
            "cv": parent_meta["validation"]["cv"],
            "selected_alpha": parent_meta["validation"]["selected_alpha"],
            "selected_C": parent_meta["validation"]["selected_C"],
            "selected_tag": parent_meta["validation"]["selected_tag"],
            "thresholds": {name: float(thresholds[name]) for name in BUCKET_NAMES},
            "cell_definitions": config["cells"],
            "oof_cell_rule": holdout["cell_rule"],
            "oof_global_threshold": holdout["global_threshold"],
            "oof_parent_length_rule": holdout["parent_length_rule"],
            "oof_per_cell": holdout["per_cell"],
            "oof_flips_vs_parent": holdout["flips_vs_parent"],
            "oof_flips_vs_global": holdout["flips_vs_global"],
            "oof_per_source": holdout["per_source_oof"],
            "nested_5fold": nested,
            "bootstrap": boot,
            "official_eval": "post-freeze diagnostics are in training-report.json; "
                             "model.json was frozen before the 256 rows were read",
        }
        meta["versions"] = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        }
        atomic_write_json(args.output / "model.json", meta)
        atomic_write_json(args.output / "training-seed.json",
                          {"seed": SEED, "campaign_seed": CAMPAIGN_SEED, "threads": 1,
                           "weights_training_seed": 2184337686,
                           "parent_calibration_seed": 829796436,
                           "note": "weights are the frozen parent variant-r0005-01 weights; "
                                   "this seed drives the threshold calibration and bootstrap"})
        model_sha = hashlib.sha256((args.output / "model.json").read_bytes()).hexdigest()
        frozen = {"model_sha256": model_sha,
                  "thresholds": {name: float(thresholds[name]) for name in BUCKET_NAMES},
                  "note": "model.json written before the official eval rows were read"}
        save_checkpoint(args.state, "freeze", digest, {"unused": np.array([0])}, frozen)
        print("[freeze] model.json sha256", model_sha, flush=True)

    # ---- stage 7: post-freeze diagnostics on the 256 official evaluation rows
    checkpoint = load_checkpoint(args.state, "eval", digest)
    if checkpoint is not None:
        eval_scores = checkpoint[0]["scores_eval"].astype(np.float64)
        eval_y = checkpoint[0]["y_eval"].astype(np.int64)
        eval_lengths = checkpoint[0]["lengths_eval"].astype(np.int64)
        eval_is_ascii = checkpoint[0]["is_ascii_eval"].astype(bool)
        eval_codes = checkpoint[0]["codes_eval"].astype(np.int8)
        eval_diag = checkpoint[1]["diagnostics"]
        print("[eval] resumed", flush=True)
    else:
        assert frozen["thresholds"] == {name: float(thresholds[name]) for name in BUCKET_NAMES}, \
            "thresholds changed after the freeze"
        eval_rows = [json.loads(line) for line in
                     args.eval.read_text(encoding="utf-8").splitlines() if line.strip()]
        eval_y = np.array([int(row["reference"]) for row in eval_rows], dtype=np.int64)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import solve  # candidate feature extractor
        table, bias = load_weight_table(args.parent / "model.json", args.parent / "weights.bin")
        assert bias == parent_bias and len(table) == parent_weights
        eval_scores = score_texts([row["input"] for row in eval_rows], table, bias,
                                  solve.feature_counts)
        eval_norm = [solve.normalize(row["input"]) for row in eval_rows]
        eval_lengths = np.array([len(value) for value in eval_norm], dtype=np.int64)
        eval_is_ascii = np.array([value.isascii() for value in eval_norm], dtype=bool)
        eval_codes = cell_codes(eval_lengths, eval_is_ascii)
        # verify the candidate feature extractor is identical to the parent's on every eval row
        spec = importlib.util.spec_from_file_location("parent_solve", args.parent / "solve.py")
        parent_solve = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parent_solve)
        for row in eval_rows:
            assert parent_solve.feature_counts(row["input"]) == solve.feature_counts(row["input"]), \
                "candidate feature extraction differs from the parent"
        lcodes = length_codes(eval_lengths)
        pred_c = rule_predictions(eval_scores, eval_codes, thresholds)
        pred_g = eval_scores >= thresholds["global"]
        pred_p = length_predictions(eval_scores, lcodes, {
            "global": thresholds["global"],
            "short": PARENT_LENGTH_THRESHOLDS["short"],
            "medium": PARENT_LENGTH_THRESHOLDS["medium"],
            "long": PARENT_LENGTH_THRESHOLDS["long"],
        })
        eval_diag = {
            "cell_rule": diagnostics(eval_y, pred_c),
            "global_threshold": diagnostics(eval_y, pred_g),
            "parent_length_rule": diagnostics(eval_y, pred_p),
            "per_cell": {},
            "flips_vs_parent": {},
            "cell_counts": {name: int((eval_codes == code).sum())
                            for code, name in enumerate(BUCKET_NAMES)},
            "cell_positives": {name: int(eval_y[eval_codes == code].sum())
                               for code, name in enumerate(BUCKET_NAMES)},
        }
        for code, name in enumerate(BUCKET_NAMES):
            mask = eval_codes == code
            if not mask.any():
                continue
            eval_diag["per_cell"][name] = {
                "n": int(mask.sum()), "positives": int(eval_y[mask].sum()),
                "cell_rule": diagnostics(eval_y[mask], pred_c[mask]),
                "parent_length_rule": diagnostics(eval_y[mask], pred_p[mask]),
                "global_threshold": diagnostics(eval_y[mask], pred_g[mask]),
            }
            changed = mask & (pred_c != pred_p)
            eval_diag["flips_vs_parent"][name] = {
                "n_changed": int(changed.sum()),
                "block_to_pass": int(np.sum(changed & pred_p & ~pred_c)),
                "pass_to_block": int(np.sum(changed & ~pred_p & pred_c)),
                "block_to_pass_labels": np.bincount(
                    eval_y[changed & pred_p & ~pred_c], minlength=2).tolist(),
                "pass_to_block_labels": np.bincount(
                    eval_y[changed & ~pred_p & pred_c], minlength=2).tolist(),
            }
        save_checkpoint(args.state, "eval", digest,
                        {"scores_eval": eval_scores, "y_eval": eval_y,
                         "lengths_eval": eval_lengths, "is_ascii_eval": eval_is_ascii,
                         "codes_eval": eval_codes},
                        {"rows": int(len(eval_y)), "positive": int(eval_y.sum()),
                         "diagnostics": eval_diag,
                         "note": "post-freeze only; model.json was frozen before this stage"})
        print("[eval]", json.dumps({k: eval_diag[k] for k in
                                    ("cell_rule", "global_threshold", "parent_length_rule")},
                                   ensure_ascii=False), flush=True)

    # ---- stage 8: report
    report = {
        "config": config,
        "config_digest": digest,
        "thresholds": {name: float(thresholds[name]) for name in BUCKET_NAMES},
        "threshold_details": threshold_details,
        "holdout": holdout,
        "nested": nested,
        "bootstrap": boot,
        "official_eval_diagnostics": eval_diag,
        "weights_sha256": weights_digest,
        "parent_solve_sha256": parent_solve_digest,
        "candidate_solve_sha256": candidate_solve_digest,
        "model_sha256": frozen["model_sha256"],
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "note": ("calibration-only candidate: no optimizer/scheduler state because the model "
                 "is frozen; checkpoints hold the OOF reconstruction, cell definitions, "
                 "thresholds, nested and bootstrap results, the frozen model.json digest and "
                 "the post-freeze eval scores"),
    }
    atomic_write_json(args.output / "training-report.json", report)
    print("[report] written", flush=True)


def select_length_thresholds(y: np.ndarray, scores: np.ndarray, lengths: np.ndarray,
                             mask: np.ndarray, grid_points: int = GRID_POINTS,
                             fraction: float = SMOOTH_FRACTION) -> tuple[dict, dict]:
    """Nested baseline: the parent's length-only rule re-selected on ``mask``."""
    ys, ss, ls = y[mask], scores[mask], lengths[mask]
    if len(ys) == 0:
        raise ValueError("empty threshold-selection set")
    t_global, curve_global = smooth_argmax(ys, ss, grid_points, fraction)
    thresholds = {"global": t_global}
    details = {"global": {"threshold": t_global, "curve_max": curve_global,
                          "n": int(len(ys)), "positives": int(ys.sum())}}
    for name, lo, hi in (("short", 1, SHORT_MAX), ("medium", SHORT_MAX + 1, MEDIUM_MAX),
                         ("long", MEDIUM_MAX + 1, None)):
        bucket_mask = ls >= lo
        if hi is not None:
            bucket_mask &= ls <= hi
        n_bucket = int(bucket_mask.sum())
        n_pos = int(ys[bucket_mask].sum()) if n_bucket else 0
        if n_bucket < 10 or n_pos == 0 or n_pos == n_bucket:
            thresholds[name] = t_global
            details[name] = {"threshold": t_global, "fallback": "global",
                             "n": n_bucket, "positives": n_pos}
            continue
        t_b, curve_b = smooth_argmax(ys[bucket_mask], ss[bucket_mask], grid_points, fraction)
        thresholds[name] = t_b
        details[name] = {"threshold": t_b, "curve_max": curve_b,
                         "n": n_bucket, "positives": n_pos}
    return thresholds, details


if __name__ == "__main__":
    main()