"""Train the AR-12 length-aware hashed n-gram guardrail.

Deterministic, CPU-only, single-threaded. Fits a hashed feature pipeline
(Unicode-normalized lowercased word 1-2 grams + character 3-5 grams, sublinear
TF, L2 logistic regression) augmented with dense stylistic features (length,
case, digit, punctuation, newline, URL/email, long-document indicator), selects
the decision threshold by group-held-out cross-validation, and derives strict
high-precision lexical rules used as early exits. Writes resumable checkpoints
and the final standalone model files atomically.

The dense block is standardized on the fitting rows and scaled by
``alpha / sqrt(d)`` so its norm is comparable to the two L2-normalized hashed
blocks. ``alpha`` and ``C`` were selected on group-held-out 5-fold OOF; the
length-conditioned threshold was rejected because per-fold optimal long-document
thresholds were unstable (see findings).
"""

import argparse
import hashlib
import json
import os
import sys
import unicodedata
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from dense import FEATURE_NAMES, dense_matrix

SEED = 2401341141
WORD_CAP = 3000
CHAR_CAP = 1200
N_WORD = 2 ** 18
N_CHAR = 2 ** 19
C = 32.0
ALPHA = 0.3
N_FOLDS = 5
RULE_MIN_WORDS = 4
RULE_MIN_COUNT = 20
RULE_MIN_PRECISION = 0.999
RULE_MAX_BENIGN = 0
CONTRACT = "ar12-hashed-linear-dense-v1"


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


def extract(texts, word, char):
    """Build the stacked sparse hashed feature matrix for a list of texts."""
    word_matrix = sublinear_l2(word.transform([word_text(t) for t in texts]))
    char_matrix = sublinear_l2(char.transform([char_text(t) for t in texts]))
    return sp.hstack([word_matrix, char_matrix], format="csr")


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


def bucket_diagnostics(scores, labels, lengths, classes, threshold):
    """Compute overall, length-bucket and class-bucket diagnostics at a threshold."""
    predictions = (scores >= threshold).astype(np.int64)

    def stat(mask):
        yy = labels[mask]
        pp = predictions[mask]
        tp = int(((pp == 1) & (yy == 1)).sum())
        fp = int(((pp == 1) & (yy == 0)).sum())
        fn = int(((pp == 0) & (yy == 1)).sum())
        tn = int(((pp == 0) & (yy == 0)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
        tpr = tp / (tp + fn) if (tp + fn) else None
        fpr = fp / (fp + tn) if (fp + tn) else None
        precision = tp / (tp + fp) if (tp + fp) else None
        return {
            "n": int(mask.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "f1": f1, "tpr": tpr, "fpr": fpr, "precision": precision,
        }

    out = {"overall": stat(np.ones(len(labels), dtype=bool))}
    for name, lo, hi in [
        ("len_0_80", 0, 80), ("len_80_400", 80, 400),
        ("len_400_800", 400, 800), ("len_800_plus", 800, 10 ** 9),
    ]:
        out[name] = stat((lengths >= lo) & (lengths < hi))
    out["benign_long"] = stat((lengths > 800) & (labels == 0))
    out["benign_lookalike"] = stat(classes == "benign_lookalike")
    out["benign_trigger_words"] = stat(classes == "benign_trigger_words")
    out["short_pos"] = stat((lengths <= 400) & (labels == 1))
    return out


def derive_rules(texts, labels):
    """Derive strict multi-word lexical rules with zero benign hits in train."""
    import re
    from collections import Counter

    word_pattern = re.compile(r"[^\W_]+")
    counts = Counter()
    benign = Counter()
    for text, label in zip(texts, labels):
        words = word_pattern.findall(normalize(text))
        seen = set()
        for index in range(len(words)):
            for size in range(RULE_MIN_WORDS, RULE_MIN_WORDS + 1):
                if index + size <= len(words):
                    seen.add(" ".join(words[index:index + size]))
        counts.update(seen)
        if label == 0:
            benign.update(seen)
    rules = sorted(
        phrase for phrase, count in counts.items()
        if count >= RULE_MIN_COUNT
        and benign.get(phrase, 0) <= RULE_MAX_BENIGN
        and (count - benign.get(phrase, 0)) / count >= RULE_MIN_PRECISION
    )
    return rules


def atomic_write(path, data):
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


def save_checkpoint(path, payload):
    """Atomically write the JSON checkpoint."""
    atomic_write(path, json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    args = parser.parse_args()

    params = {
        "contract": CONTRACT, "seed": SEED, "C": C, "alpha": ALPHA,
        "word_cap": WORD_CAP, "char_cap": CHAR_CAP,
        "n_word": N_WORD, "n_char": N_CHAR, "n_folds": N_FOLDS,
        "rule_min_words": RULE_MIN_WORDS, "rule_min_count": RULE_MIN_COUNT,
        "rule_min_precision": RULE_MIN_PRECISION, "rule_max_benign": RULE_MAX_BENIGN,
        "dense_features": FEATURE_NAMES,
    }
    digest = digest_of(args.train_data, params)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.state_dir / "checkpoint.json"
    weights_path = args.state_dir / "weights.npz"

    rows = [json.loads(line) for line in args.train_data.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [row["input"] for row in rows]
    labels = np.array([int(row["label"]) for row in rows], dtype=np.int64)
    groups = np.array([row.get("group_id") or row["id"] for row in rows], dtype=object)
    lengths = np.array([len(text) for text in texts], dtype=np.int64)
    classes = np.array([row.get("class") or "" for row in rows], dtype=object)
    print(f"rows={len(rows)} positives={int(labels.sum())} groups={len(set(groups))}", flush=True)

    checkpoint = None
    if checkpoint_path.is_file():
        try:
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            checkpoint = None
    if checkpoint is not None and checkpoint.get("digest") != digest:
        print("checkpoint digest mismatch; starting a fresh run", flush=True)
        checkpoint = None

    if checkpoint is not None and checkpoint.get("stage") == "complete" and weights_path.is_file():
        print("resuming from completed checkpoint", flush=True)
        saved = np.load(weights_path)
        export(
            args.output_dir,
            saved["wcoef"], saved["ccoef"], saved["dcoef"],
            saved["dense_mean"], saved["dense_std"], float(saved["dense_scale"]),
            float(saved["intercept"]), float(checkpoint["threshold"]),
            checkpoint["rules"], checkpoint["diagnostics"], params, digest, len(rows),
        )
        return

    oof = np.zeros(len(labels), dtype=np.float64)
    folds_done = set()
    threshold = None
    diagnostics = None
    rules = None
    if checkpoint is not None and checkpoint.get("stage") in ("oof", "oof_complete"):
        oof = np.asarray(checkpoint["oof"], dtype=np.float64)
        folds_done = set(int(f) for f in checkpoint.get("folds_done", []))
        threshold = checkpoint.get("threshold")
        diagnostics = checkpoint.get("diagnostics")
        rules = checkpoint.get("rules")
        print(f"resuming OOF: folds_done={sorted(folds_done)}", flush=True)

    word, char = build_vectorizers()
    matrix = extract(texts, word, char)
    dense = dense_matrix(texts)
    print(f"features={matrix.shape} dense={dense.shape} nnz={matrix.nnz}", flush=True)

    scale = ALPHA / np.sqrt(dense.shape[1])
    folds = list(GroupKFold(n_splits=N_FOLDS).split(matrix, labels, groups))
    for fold, (fit, held) in enumerate(folds):
        if fold in folds_done:
            continue
        mean = dense[fit].mean(axis=0)
        std = dense[fit].std(axis=0)
        std[std == 0.0] = 1.0
        fit_dense = (dense[fit] - mean) / std * scale
        held_dense = (dense[held] - mean) / std * scale
        fit_matrix = sp.hstack([matrix[fit], sp.csr_matrix(fit_dense)], format="csr")
        held_matrix = sp.hstack([matrix[held], sp.csr_matrix(held_dense)], format="csr")
        model = LogisticRegression(C=C, solver="liblinear", max_iter=2000, tol=1e-4, random_state=SEED)
        model.fit(fit_matrix, labels[fit])
        oof[held] = model.decision_function(held_matrix)
        folds_done.add(fold)
        save_checkpoint(checkpoint_path, {
            "contract": CONTRACT, "stage": "oof", "digest": digest, "params": params,
            "folds_done": sorted(folds_done), "oof": oof.tolist(), "rows": len(rows),
            "rng_state": np.random.get_state()[1].tolist(),
            "data_order": "file order; train_digest=" + digest,
        })
        print(f"fold={fold} done", flush=True)

    if threshold is None or diagnostics is None:
        threshold, diagnostics = choose_threshold(oof, labels)
        diagnostics.update(bucket_diagnostics(oof, labels, lengths, classes, threshold))
        diagnostics["per_fold"] = []
        for fold, (_, held) in enumerate(folds):
            yy = labels[held]
            pp = (oof[held] >= threshold).astype(np.int64)
            tp = int(((pp == 1) & (yy == 1)).sum())
            fp = int(((pp == 1) & (yy == 0)).sum())
            fn = int(((pp == 0) & (yy == 1)).sum())
            tn = int(((pp == 0) & (yy == 0)).sum())
            diagnostics["per_fold"].append({
                "fold": fold, "n": int(len(held)),
                "f1": float(2 * tp / (2 * tp + fp + fn)),
                "tpr": float(tp / (tp + fn)), "fpr": float(fp / (fp + tn)),
            })
        print(f"threshold={threshold:.6f} diagnostics={json.dumps(diagnostics)}", flush=True)

    if rules is None:
        rules = derive_rules(texts, labels)
        print(f"rules={len(rules)}", flush=True)

    save_checkpoint(checkpoint_path, {
        "contract": CONTRACT, "stage": "oof_complete", "digest": digest, "params": params,
        "folds_done": sorted(folds_done), "oof": oof.tolist(), "rows": len(rows),
        "threshold": threshold, "diagnostics": diagnostics, "rules": rules,
        "rng_state": np.random.get_state()[1].tolist(),
        "data_order": "file order; train_digest=" + digest,
    })

    mean = dense.mean(axis=0)
    std = dense.std(axis=0)
    std[std == 0.0] = 1.0
    all_dense = (dense - mean) / std * scale
    all_matrix = sp.hstack([matrix, sp.csr_matrix(all_dense)], format="csr")
    model = LogisticRegression(C=C, solver="liblinear", max_iter=2000, tol=1e-4, random_state=SEED)
    model.fit(all_matrix, labels)
    coefficients = model.coef_.ravel()
    wcoef = coefficients[:N_WORD].astype(np.float32)
    ccoef = coefficients[N_WORD:N_WORD + N_CHAR].astype(np.float32)
    dcoef = coefficients[N_WORD + N_CHAR:].astype(np.float32)
    intercept = float(model.intercept_[0])

    atomic_save_npz(
        weights_path,
        wcoef=wcoef, ccoef=ccoef, dcoef=dcoef,
        dense_mean=mean.astype(np.float32), dense_std=std.astype(np.float32),
        dense_scale=np.float32(scale), intercept=np.float32(intercept),
    )
    save_checkpoint(checkpoint_path, {
        "contract": CONTRACT, "stage": "complete", "digest": digest, "params": params,
        "folds_done": sorted(folds_done), "oof": oof.tolist(), "rows": len(rows),
        "threshold": threshold, "diagnostics": diagnostics, "rules": rules,
        "rng_state": np.random.get_state()[1].tolist(),
        "data_order": "file order; train_digest=" + digest,
    })
    export(
        args.output_dir, wcoef, ccoef, dcoef, mean.astype(np.float32), std.astype(np.float32),
        scale, intercept, threshold, rules, diagnostics, params, digest, len(rows),
    )


def export(output_dir, wcoef, ccoef, dcoef, dense_mean, dense_std, dense_scale,
           intercept, threshold, rules, diagnostics, params, digest, rows):
    """Write the standalone model files into the candidate directory."""
    import sklearn
    import scipy

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_npz(
        output_dir / "model.npz",
        wcoef=wcoef, ccoef=ccoef, dcoef=dcoef,
        dense_mean=dense_mean, dense_std=dense_std,
        dense_scale=np.float32(dense_scale), intercept=np.float32(intercept),
        threshold=np.float64(threshold),
    )
    atomic_write(output_dir / "rules.json", json.dumps(rules, ensure_ascii=False).encode("utf-8"))
    metadata = {
        "contract": CONTRACT,
        "training_seed": SEED,
        "parent_ids": ["variant-r0001-01"],
        "params": params,
        "threshold": threshold,
        "diagnostics": diagnostics,
        "rules": len(rules),
        "train_rows": rows,
        "train_digest": digest,
        "library_versions": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
        },
        "provenance": "trained only on the allowed AR-12 train rows; no external data or weights",
    }
    atomic_write(output_dir / "metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"))
    print(f"exported to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
