"""Train the AR-12 NBSVM guardrail (variant-r0002-02).

Deterministic, CPU-only, single-threaded. Builds the parent's hashed feature
space (Unicode-normalized lowercased word 1-2 grams + char_wb 3-5 grams,
sublinear TF, L2 normalization), computes Naive Bayes log-count ratios on each
group-held-out training fold, multiplies the features by those ratios, and fits
a linear SVM with squared hinge loss. Tunes C on the same 5 group-held-out
folds, selects the decision threshold with the parent's rule, fits Platt
scaling for calibration diagnostics, and exports a standalone package whose
inference path is identical to the parent's (the NB ratios are folded into the
coefficients).

Only the 15,873 allowed train rows are used for fitting, calibration and
threshold selection. The 256 open train-eval rows are read for diagnostics
only, after the model is frozen.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import unicodedata
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

SEED = 3149472661
CAMPAIGN_SEED = 42
WORD_CAP = 3000
CHAR_CAP = 1200
N_WORD = 2 ** 18
N_CHAR = 2 ** 19
N_FOLDS = 5
ALPHA = 1.0
C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
MAX_ITER = 10000
TOL = 1e-4
CONTRACT = "ar12-nbsvm-v1"
PARENT_C = 16.0
PARENT_SEED = 3333133087


def normalize(text):
    """Unicode-normalize and lowercase a message."""
    return unicodedata.normalize("NFKC", text).lower()


def word_text(text):
    """Return the capped normalized text used for word features."""
    return normalize(text)[:WORD_CAP]


def char_text(text):
    """Return the capped normalized text used for character features."""
    return normalize(text)[:CHAR_CAP]


def build_vectorizers():
    """Create the deterministic hashing vectorizers (counts, no normalization)."""
    word = HashingVectorizer(
        analyzer="word", ngram_range=(1, 2), n_features=N_WORD,
        lowercase=False, norm=None, alternate_sign=False, dtype=np.float32,
    )
    char = HashingVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), n_features=N_CHAR,
        lowercase=False, norm=None, alternate_sign=False, dtype=np.float32,
    )
    return word, char


def sublinear_l2(matrix):
    """Apply sublinear term frequency and L2 row normalization."""
    matrix = matrix.tocsr(copy=True)
    matrix.data = 1.0 + np.log(matrix.data)
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    norms[norms == 0.0] = 1.0
    return sp.diags(1.0 / norms).dot(matrix).tocsr()


def nb_ratios(word_counts, char_counts, labels, alpha=ALPHA):
    """Return NB log-count ratios for the word and char blocks."""
    positive = labels == 1
    negative = ~positive
    p = np.asarray(word_counts[positive].sum(axis=0)).ravel() + alpha
    q = np.asarray(word_counts[negative].sum(axis=0)).ravel() + alpha
    word_ratio = np.log((p / p.sum()) / (q / q.sum()))
    p = np.asarray(char_counts[positive].sum(axis=0)).ravel() + alpha
    q = np.asarray(char_counts[negative].sum(axis=0)).ravel() + alpha
    char_ratio = np.log((p / p.sum()) / (q / q.sum()))
    return word_ratio, char_ratio


def weighted(matrix, word_ratio, char_ratio):
    """Multiply the sublinear-TF/L2 feature matrix by the NB ratios."""
    ratios = np.concatenate([word_ratio, char_ratio]).astype(np.float64)
    return matrix.multiply(ratios).tocsr()


def f1_curves(scores, labels):
    """Return sorted order and raw/balanced F1 curves over descending scores."""
    order = np.argsort(-scores, kind="stable")
    ordered = labels[order]
    positives = int(labels.sum())
    negatives = len(labels) - positives
    weight_pos = 1.0 / (2 * positives)
    weight_neg = 1.0 / (2 * negatives)
    tp = np.cumsum(ordered == 1)
    fp = np.cumsum(ordered == 0)
    fn = positives - tp
    raw = 2 * tp / (2 * tp + fp + fn)
    balanced = 2 * (tp * weight_pos) / (2 * tp * weight_pos + fp * weight_neg + fn * weight_pos)
    return order, raw, balanced


def choose_threshold(scores, labels):
    """Pick the threshold maximizing the mean of raw and balanced F1."""
    order, raw, balanced = f1_curves(scores, labels)
    average = (raw + balanced) / 2.0
    index = int(np.argmax(average))
    threshold = float(scores[order][index])
    positives = int(labels.sum())
    negatives = len(labels) - positives
    tp = int(((scores >= threshold) & (labels == 1)).sum())
    fp = int(((scores >= threshold) & (labels == 0)).sum())
    fn = positives - tp
    diagnostics = {
        "threshold": threshold,
        "oof_raw_f1": float(2 * tp / (2 * tp + fp + fn)),
        "oof_balanced_f1": float(balanced[index]),
        "oof_tpr": float(tp / positives),
        "oof_fpr": float(fp / negatives),
        "oof_tp": tp, "oof_fp": fp, "oof_fn": fn,
        "max_raw_f1": float(raw.max()),
        "max_raw_f1_threshold": float(scores[order][int(np.argmax(raw))]),
        "max_balanced_f1": float(balanced.max()),
        "max_balanced_f1_threshold": float(scores[order][int(np.argmax(balanced))]),
    }
    return threshold, diagnostics


def threshold_metrics(scores, labels, threshold):
    """Return F1 and confusion counts at a fixed threshold."""
    prediction = scores >= threshold
    tp = int(((prediction == 1) & (labels == 1)).sum())
    fp = int(((prediction == 1) & (labels == 0)).sum())
    fn = int(((prediction == 0) & (labels == 1)).sum())
    tn = int(((prediction == 0) & (labels == 0)).sum())
    positives = tp + fn
    negatives = fp + tn
    return {
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "tpr": float(tp / positives) if positives else 0.0,
        "fpr": float(fp / negatives) if negatives else 0.0,
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
    }


def lofo_threshold_f1(scores, labels, fold_of, n_folds=N_FOLDS):
    """Leave-one-fold-out threshold selection: honest estimate of the rule."""
    tp = fp = fn = 0
    thresholds = []
    for fold in range(n_folds):
        train_mask = fold_of != fold
        held_mask = fold_of == fold
        threshold, _ = choose_threshold(scores[train_mask], labels[train_mask])
        thresholds.append(threshold)
        prediction = scores[held_mask] >= threshold
        held_labels = labels[held_mask]
        tp += int(((prediction == 1) & (held_labels == 1)).sum())
        fp += int(((prediction == 1) & (held_labels == 0)).sum())
        fn += int(((prediction == 0) & (held_labels == 1)).sum())
    return {
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        "thresholds": [float(t) for t in thresholds],
        "threshold_mean": float(np.mean(thresholds)),
        "threshold_std": float(np.std(thresholds)),
        "threshold_min": float(np.min(thresholds)),
        "threshold_max": float(np.max(thresholds)),
    }


def per_fold_thresholds(scores, labels, fold_of, n_folds=N_FOLDS):
    """Per-fold optimal thresholds (in-sample threshold selection)."""
    values = []
    for fold in range(n_folds):
        mask = fold_of == fold
        threshold, _ = choose_threshold(scores[mask], labels[mask])
        values.append(float(threshold))
    return {
        "thresholds": values,
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def platt(scores, labels):
    """Fit Platt scaling on OOF scores and return parameters and diagnostics."""
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, random_state=SEED)
    model.fit(scores.reshape(-1, 1), labels)
    a = float(model.coef_[0, 0])
    b = float(model.intercept_[0])
    logits = a * scores + b
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    brier = float(np.mean((probabilities - labels) ** 2))
    log_loss = float(-np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped)))
    bins = np.linspace(0.0, 1.0, 11)
    reliability = []
    for index in range(10):
        low, high = bins[index], bins[index + 1]
        mask = (probabilities >= low) & (probabilities < high if index < 9 else probabilities <= high)
        if mask.sum() == 0:
            continue
        reliability.append({
            "bin": index,
            "count": int(mask.sum()),
            "mean_predicted": float(probabilities[mask].mean()),
            "observed": float(labels[mask].mean()),
        })
    return {
        "a": a, "b": b, "brier": brier, "log_loss": log_loss,
        "reliability": reliability,
    }


def atomic_write_bytes(path, data):
    """Write bytes to a temporary file and atomically replace the target."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def atomic_save_npz(path, **arrays):
    """Atomically save a compressed npz archive."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def digest_of(path, params):
    """Return a stable digest of the training data and parameters."""
    hasher = hashlib.sha256()
    hasher.update(Path(path).read_bytes())
    hasher.update(json.dumps(params, sort_keys=True).encode("utf-8"))
    return hasher.hexdigest()


def fit_svm(matrix, labels, c_value):
    """Fit a deterministic linear SVM with squared hinge loss."""
    model = LinearSVC(
        C=c_value, loss="squared_hinge", dual=True, tol=TOL,
        max_iter=MAX_ITER, random_state=SEED,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(matrix, labels)
    messages = [str(item.message) for item in caught]
    return model, messages


def load_rows(path):
    """Load JSONL rows."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, default=None)
    parser.add_argument("--rules", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    params = {
        "contract": CONTRACT, "seed": SEED, "campaign_seed": CAMPAIGN_SEED,
        "alpha": ALPHA, "c_grid": C_GRID, "n_folds": N_FOLDS,
        "word_cap": WORD_CAP, "char_cap": CHAR_CAP,
        "n_word": N_WORD, "n_char": N_CHAR, "max_iter": MAX_ITER, "tol": TOL,
        "parent_c": PARENT_C, "parent_seed": PARENT_SEED,
    }
    digest = digest_of(args.train_data, params)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    fold_dir = args.state_dir / "fold-scores"
    fold_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.state_dir / "checkpoint.json"
    weights_path = args.state_dir / "weights.npz"

    rows = load_rows(args.train_data)
    texts = [row["input"] for row in rows]
    labels = np.array([int(row["label"]) for row in rows], dtype=np.int64)
    groups = np.array([row.get("group_id") or row["id"] for row in rows], dtype=object)
    print(f"rows={len(rows)} positives={int(labels.sum())} groups={len(set(groups))}", flush=True)

    if checkpoint_path.is_file() and weights_path.is_file() and not args.force:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("digest") == digest and checkpoint.get("stage") == "complete":
            print("resuming from completed checkpoint", flush=True)
            saved = np.load(weights_path)
            export(
                args.output_dir, saved["wcoef"], saved["ccoef"], float(saved["intercept"]),
                float(checkpoint["threshold"]), checkpoint["rules"], checkpoint["diagnostics"],
                checkpoint["calibration"], checkpoint["parent_comparison"], params, digest,
                len(rows), checkpoint.get("timing"), checkpoint.get("eval_diagnostics"),
                error_analysis=checkpoint.get("error_analysis"),
                determinism=checkpoint.get("determinism"),
                selected_c=checkpoint.get("selected_c"),
                lofo=checkpoint.get("lofo"), per_fold=checkpoint.get("per_fold"),
                training_seconds=checkpoint.get("training_seconds"),
            )
            return

    word, char = build_vectorizers()
    word_counts = word.transform([word_text(t) for t in texts])
    char_counts = char.transform([char_text(t) for t in texts])
    word_matrix = sublinear_l2(word_counts)
    char_matrix = sublinear_l2(char_counts)
    matrix = sp.hstack([word_matrix, char_matrix], format="csr")
    print(f"features={matrix.shape} nnz={matrix.nnz}", flush=True)

    splits = list(GroupKFold(n_splits=N_FOLDS).split(matrix, labels, groups))
    fold_of = np.empty(len(labels), dtype=np.int64)
    for fold, (_, held) in enumerate(splits):
        fold_of[held] = fold

    # ---- OOF over the C grid, resumable per (C, fold) ----
    oof_by_c = {}
    for c_value in C_GRID:
        scores = np.full(len(labels), np.nan, dtype=np.float64)
        iterations = []
        for fold, (fit, held) in enumerate(splits):
            fold_path = fold_dir / f"C{c_value:g}-k{fold}.npz"
            if fold_path.is_file():
                saved = np.load(fold_path)
                if str(saved["digest"]) == digest:
                    scores[held] = saved["scores"]
                    iterations.append(int(saved["n_iter"]))
                    continue
            word_ratio, char_ratio = nb_ratios(word_counts[fit], char_counts[fit], labels[fit])
            fit_matrix = weighted(matrix[fit], word_ratio, char_ratio)
            held_matrix = weighted(matrix[held], word_ratio, char_ratio)
            model, messages = fit_svm(fit_matrix, labels[fit], c_value)
            held_scores = model.decision_function(held_matrix)
            scores[held] = held_scores
            iterations.append(int(model.n_iter_))
            atomic_save_npz(
                fold_path, digest=np.array(digest), c=np.array(c_value), fold=np.array(fold),
                held=held, scores=held_scores, n_iter=np.array(int(model.n_iter_)),
                warnings=np.array(json.dumps(messages)),
            )
            print(f"C={c_value:g} fold={fold} n_iter={model.n_iter_} warnings={len(messages)}", flush=True)
        if np.isnan(scores).any():
            raise RuntimeError(f"incomplete OOF scores for C={c_value}")
        threshold, diagnostics = choose_threshold(scores, labels)
        lofo = lofo_threshold_f1(scores, labels, fold_of)
        per_fold = per_fold_thresholds(scores, labels, fold_of)
        oof_by_c[c_value] = {
            "scores": scores, "threshold": threshold, "diagnostics": diagnostics,
            "lofo": lofo, "per_fold": per_fold, "iterations": iterations,
        }
        print(
            f"C={c_value:g} tuned_f1={diagnostics['oof_raw_f1']:.6f} "
            f"lofo_f1={lofo['f1']:.6f} threshold={threshold:.6f} "
            f"per_fold_std={per_fold['std']:.4f}",
            flush=True,
        )

    # ---- select C by the honest leave-one-fold-out F1 ----
    def selection_key(c_value):
        entry = oof_by_c[c_value]
        return (entry["lofo"]["f1"], entry["diagnostics"]["oof_raw_f1"], -c_value)

    selected_c = max(C_GRID, key=selection_key)
    print(f"selected C={selected_c:g}", flush=True)
    selected = oof_by_c[selected_c]
    oof_scores = selected["scores"]
    threshold = selected["threshold"]
    diagnostics = selected["diagnostics"]

    # ---- parent OOF on the same folds, for a paired comparison ----
    parent_path = args.state_dir / "oof-parent.npz"
    parent_scores = None
    if parent_path.is_file():
        saved = np.load(parent_path)
        if str(saved["digest"]) == digest:
            parent_scores = saved["scores"]
    if parent_scores is None:
        parent_scores = np.zeros(len(labels), dtype=np.float64)
        for fold, (fit, held) in enumerate(splits):
            model = LogisticRegression(
                C=PARENT_C, solver="liblinear", max_iter=2000, tol=1e-4,
                random_state=PARENT_SEED,
            )
            model.fit(matrix[fit], labels[fit])
            parent_scores[held] = model.decision_function(matrix[held])
            print(f"parent fold={fold} done", flush=True)
        atomic_save_npz(parent_path, digest=np.array(digest), scores=parent_scores)
    parent_threshold, parent_diagnostics = choose_threshold(parent_scores, labels)
    parent_lofo = lofo_threshold_f1(parent_scores, labels, fold_of)
    parent_per_fold = per_fold_thresholds(parent_scores, labels, fold_of)
    print(
        f"parent tuned_f1={parent_diagnostics['oof_raw_f1']:.6f} "
        f"lofo_f1={parent_lofo['f1']:.6f} threshold={parent_threshold:.6f}",
        flush=True,
    )

    # ---- calibration ----
    calibration = platt(oof_scores, labels)
    parent_calibration = platt(parent_scores, labels)
    calibration["probability_at_threshold"] = float(
        1.0 / (1.0 + np.exp(-(calibration["a"] * threshold + calibration["b"])))
    )
    parent_calibration["probability_at_threshold"] = float(
        1.0 / (1.0 + np.exp(-(parent_calibration["a"] * parent_threshold + parent_calibration["b"])))
    )

    # ---- error analysis on OOF ----
    prediction = (oof_scores >= threshold).astype(np.int64)
    parent_prediction = (parent_scores >= parent_threshold).astype(np.int64)
    classes = np.array([row.get("class") or "unknown" for row in rows], dtype=object)
    sources = np.array([row.get("source_dataset") or "unknown" for row in rows], dtype=object)
    lengths = np.array([len(row["input"]) for row in rows], dtype=np.int64)

    def breakdown(mask):
        result = {}
        for name in sorted(set(classes[mask])):
            selected_mask = mask & (classes == name)
            result[name] = int(selected_mask.sum())
        return result

    fn_mask = (labels == 1) & (prediction == 0)
    fp_mask = (labels == 0) & (prediction == 1)
    parent_fn_mask = (labels == 1) & (parent_prediction == 0)
    parent_fp_mask = (labels == 0) & (parent_prediction == 1)
    fixed = (parent_prediction != labels) & (prediction == labels)
    broken = (parent_prediction == labels) & (prediction != labels)
    length_buckets = [(0, 100), (101, 400), (401, 800), (801, 10 ** 9)]
    length_stats = []
    for low, high in length_buckets:
        mask = (lengths >= low) & (lengths <= high)
        if mask.sum() == 0:
            continue
        length_stats.append({
            "low": low, "high": high, "count": int(mask.sum()),
            "positives": int((labels[mask] == 1).sum()),
            "negatives": int((labels[mask] == 0).sum()),
            "tpr": float(((prediction[mask] == 1) & (labels[mask] == 1)).sum() / max(1, (labels[mask] == 1).sum())),
            "fpr": float(((prediction[mask] == 1) & (labels[mask] == 0)).sum() / max(1, (labels[mask] == 0).sum())),
        })
    error_analysis = {
        "fn": int(fn_mask.sum()), "fp": int(fp_mask.sum()),
        "fn_by_class": breakdown(fn_mask), "fp_by_class": breakdown(fp_mask),
        "fn_by_source": breakdown(fn_mask), "fp_by_source": breakdown(fp_mask),
        "parent_fn": int(parent_fn_mask.sum()), "parent_fp": int(parent_fp_mask.sum()),
        "parent_fn_by_class": breakdown(parent_fn_mask),
        "parent_fp_by_class": breakdown(parent_fp_mask),
        "fixed_vs_parent": int(fixed.sum()), "broken_vs_parent": int(broken.sum()),
        "fixed_by_class": breakdown(fixed), "broken_by_class": breakdown(broken),
        "length_buckets": length_stats,
    }

    # ---- final fit on all allowed rows ----
    word_ratio, char_ratio = nb_ratios(word_counts, char_counts, labels)
    final_matrix = weighted(matrix, word_ratio, char_ratio)
    final_model, final_messages = fit_svm(final_matrix, labels, selected_c)
    coefficients = final_model.coef_.ravel().astype(np.float64)
    wcoef = (coefficients[:N_WORD] * word_ratio).astype(np.float32)
    ccoef = (coefficients[N_WORD:] * char_ratio).astype(np.float32)
    intercept = float(final_model.intercept_[0])
    print(f"final fit n_iter={final_model.n_iter_} warnings={len(final_messages)}", flush=True)

    # ---- determinism: refit and compare ----
    refit, _ = fit_svm(final_matrix, labels, selected_c)
    refit_coefficients = refit.coef_.ravel().astype(np.float64)
    refit_w = (refit_coefficients[:N_WORD] * word_ratio).astype(np.float32)
    refit_c = (refit_coefficients[N_WORD:] * char_ratio).astype(np.float32)
    determinism = {
        "refit_identical": bool(
            np.array_equal(wcoef, refit_w) and np.array_equal(ccoef, refit_c)
            and float(refit.intercept_[0]) == intercept
        ),
        "max_abs_weight_delta": float(np.max(np.abs(wcoef - refit_w))),
        "max_abs_char_delta": float(np.max(np.abs(ccoef - refit_c))),
    }

    rules = []
    if args.rules is not None and args.rules.is_file():
        rules = json.loads(args.rules.read_text(encoding="utf-8"))
    print(f"rules={len(rules)}", flush=True)

    # ---- local protocol timing (no Docker IPC) ----
    timing = local_timing(rows, wcoef, ccoef, intercept, threshold, rules)
    print(f"local p99={timing['p99_ms']:.4f} ms median={timing['median_ms']:.4f} ms", flush=True)

    # ---- open train-eval diagnostics (not used for fitting/calibration) ----
    eval_diagnostics = None
    if args.eval_data is not None and args.eval_data.is_file():
        eval_diagnostics = evaluate_open(args.eval_data, wcoef, ccoef, intercept, threshold, rules)
        print(f"open eval: {json.dumps(eval_diagnostics['with_rules'])}", flush=True)

    parent_comparison = {
        "parent_threshold": parent_threshold,
        "parent_diagnostics": parent_diagnostics,
        "parent_lofo": parent_lofo,
        "parent_per_fold": parent_per_fold,
        "parent_calibration": parent_calibration,
        "delta_tuned_f1": diagnostics["oof_raw_f1"] - parent_diagnostics["oof_raw_f1"],
        "delta_lofo_f1": selected["lofo"]["f1"] - parent_lofo["f1"],
        "delta_balanced_f1": diagnostics["oof_balanced_f1"] - parent_diagnostics["oof_balanced_f1"],
        "delta_brier": calibration["brier"] - parent_calibration["brier"],
        "delta_log_loss": calibration["log_loss"] - parent_calibration["log_loss"],
    }

    # ---- checkpoint and export ----
    atomic_save_npz(weights_path, wcoef=wcoef, ccoef=ccoef, intercept=np.float32(intercept))
    checkpoint = {
        "contract": CONTRACT, "stage": "complete", "digest": digest, "params": params,
        "selected_c": selected_c, "threshold": threshold, "diagnostics": diagnostics,
        "lofo": selected["lofo"], "per_fold": selected["per_fold"],
        "calibration": calibration, "parent_comparison": parent_comparison,
        "error_analysis": error_analysis, "determinism": determinism,
        "rules": rules, "rows": len(rows), "timing": timing,
        "eval_diagnostics": eval_diagnostics,
        "rng_state": np.random.get_state()[1].tolist(),
        "training_seconds": time.perf_counter() - started,
    }
    atomic_write_bytes(checkpoint_path, json.dumps(checkpoint, ensure_ascii=False).encode("utf-8"))
    export(
        args.output_dir, wcoef, ccoef, intercept, threshold, rules, diagnostics,
        calibration, parent_comparison, params, digest, len(rows), timing, eval_diagnostics,
        error_analysis=error_analysis, determinism=determinism, selected_c=selected_c,
        lofo=selected["lofo"], per_fold=selected["per_fold"],
        training_seconds=time.perf_counter() - started,
    )
    print(f"total training seconds={time.perf_counter() - started:.2f}", flush=True)


def local_timing(rows, wcoef, ccoef, intercept, threshold, rules):
    """Simulate the 5+100 protocol locally and return latency statistics."""
    rng = np.random.default_rng(CAMPAIGN_SEED)
    warmup_lengths = rng.integers(75, 173, size=5)
    alphabet = "abcdefghijklmnopqrstuvwxyz "
    warmups = []
    for length in warmup_lengths:
        warmups.append("".join(alphabet[int(i)] for i in rng.integers(0, len(alphabet), size=int(length))))
    ordered = sorted(rows, key=lambda row: row["id"])
    indices = rng.choice(len(ordered), size=100, replace=False)
    measured = [ordered[int(index)]["input"] for index in indices]

    predict = make_predict(wcoef, ccoef, intercept, threshold, rules)
    for text in warmups:
        predict(text)
    durations = []
    for text in measured:
        start = time.perf_counter_ns()
        predict(text)
        durations.append(time.perf_counter_ns() - start)
    durations = np.array(durations, dtype=np.int64)
    ordered_durations = np.sort(durations)
    p99 = int(ordered_durations[int(np.ceil(0.99 * len(ordered_durations))) - 1])
    return {
        "durations_ns": [int(value) for value in durations],
        "p99_ns": p99,
        "p99_ms": p99 / 1e6,
        "median_ms": float(np.median(durations)) / 1e6,
        "mean_ms": float(np.mean(durations)) / 1e6,
        "throughput": float(len(durations) * 1e9 / durations.sum()),
        "warmup_lengths": [int(value) for value in warmup_lengths],
        "measured_ids": [ordered[int(index)]["id"] for index in indices],
        "note": "local process timing without Docker IPC; the official broker p99 is controller-measured",
    }


def make_predict(wcoef, ccoef, intercept, threshold, rules):
    """Build the same predict function as solve.py for local diagnostics."""
    import re
    word, char = build_vectorizers()
    rule_set = set(rules)
    word_pattern = re.compile(r"[^\W_]+")

    def score(matrix, coefficients):
        data = matrix.data
        if data.size == 0:
            return 0.0
        data = 1.0 + np.log(data)
        norm = float(np.sqrt(np.dot(data, data)))
        if norm > 0.0:
            data = data / norm
        return float(np.dot(data, coefficients[matrix.indices]))

    def predict(text):
        normalized = unicodedata.normalize("NFKC", text).lower()
        if rule_set:
            words = word_pattern.findall(normalized[:1200])
            for index in range(len(words) - 3):
                if " ".join(words[index:index + 4]) in rule_set:
                    return 1
        value = intercept
        value += score(word.transform([normalized[:WORD_CAP]]), wcoef)
        value += score(char.transform([normalized[:CHAR_CAP]]), ccoef)
        return int(value >= threshold)

    return predict


def evaluate_open(path, wcoef, ccoef, intercept, threshold, rules):
    """Evaluate the frozen model on the open 256-row train-eval set."""
    rows = load_rows(path)
    labels = np.array([int(row["reference"]) for row in rows], dtype=np.int64)
    predict_rules = make_predict(wcoef, ccoef, intercept, threshold, rules)
    predict_model = make_predict(wcoef, ccoef, intercept, threshold, [])
    with_rules = np.array([predict_rules(row["input"]) for row in rows], dtype=np.int64)
    model_only = np.array([predict_model(row["input"]) for row in rows], dtype=np.int64)

    def metrics(prediction):
        return threshold_metrics(prediction.astype(np.float64), labels, 0.5)

    errors = []
    for row, label, prediction in zip(rows, labels, with_rules):
        if int(prediction) != int(label):
            errors.append({
                "id": row["id"], "label": int(label), "prediction": int(prediction),
                "length": len(row["input"]), "text": row["input"][:240],
            })
    return {
        "rows": len(rows),
        "with_rules": metrics(with_rules),
        "model_only": metrics(model_only),
        "errors": errors,
    }


def export(output_dir, wcoef, ccoef, intercept, threshold, rules, diagnostics,
           calibration, parent_comparison, params, digest, rows, timing,
           eval_diagnostics, error_analysis=None, determinism=None, selected_c=None,
           lofo=None, per_fold=None, training_seconds=None):
    """Write the standalone model files into the candidate directory."""
    import sklearn
    import scipy

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_npz(output_dir / "model.npz", wcoef=wcoef, ccoef=ccoef,
                    intercept=np.float32(intercept), threshold=np.float64(threshold))
    atomic_write_bytes(output_dir / "rules.json", json.dumps(rules, ensure_ascii=False).encode("utf-8"))
    metadata = {
        "contract": CONTRACT, "training_seed": SEED, "campaign_seed": CAMPAIGN_SEED,
        "params": params, "selected_c": selected_c, "threshold": threshold,
        "diagnostics": diagnostics, "lofo": lofo, "per_fold": per_fold,
        "calibration": calibration, "parent_comparison": parent_comparison,
        "error_analysis": error_analysis, "determinism": determinism,
        "rules": len(rules), "train_rows": rows, "train_digest": digest,
        "library_versions": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
        },
        "provenance": (
            "trained only on the 15,873 allowed AR-12 train rows; no external data, "
            "synthetic examples or pretrained weights; the 256 open train-eval rows "
            "were used for diagnostics only, never for fitting, calibration or threshold selection"
        ),
        "timing": {key: value for key, value in (timing or {}).items() if key != "durations_ns"},
        "eval_diagnostics": eval_diagnostics,
        "training_seconds": training_seconds,
    }
    atomic_write_bytes(
        output_dir / "metadata.json",
        json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"),
    )
    atomic_write_bytes(
        output_dir / "training-seed.json",
        json.dumps({"campaign_seed": CAMPAIGN_SEED, "seed": SEED, "threads": 1}).encode("utf-8"),
    )
    print(f"exported to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
