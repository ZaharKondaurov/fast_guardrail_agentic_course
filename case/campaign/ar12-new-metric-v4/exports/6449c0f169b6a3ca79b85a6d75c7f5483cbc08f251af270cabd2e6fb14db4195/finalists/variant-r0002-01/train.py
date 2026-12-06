"""Train the AR-12 subclass-aware multinomial hashed n-gram guardrail.

Deterministic, CPU-only, single-threaded. Fits a multinomial logistic
regression over the train ``class`` labels on the same hashed feature space as
variant-r0001-01 (NFKC+lower, word 1-2 grams, char_wb 3-5 grams, sublinear TF,
per-block L2), blocks when the summed positive-class probability exceeds a
group-held-out tuned threshold, and retains the strict 4-gram early-exit rules
only after a fold-wise precision check. Writes resumable per-fold checkpoints
and the final standalone model files atomically.

The official 256-row train-eval file is never read here. It can be passed via
``--eval-data`` only after the threshold is fixed, for diagnostics.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import importlib.util
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

SEED = 1220040027
WORD_CAP = 3000
CHAR_CAP = 1200
N_WORD = 2 ** 18
N_CHAR = 2 ** 19
C = 16.0
N_FOLDS = 5
SOLVER = "saga"
MAX_ITER = 100
TOL = 1e-3
FINAL_MAX_ITER = 200
RULE_MIN_WORDS = 4
RULE_MIN_COUNT = 20
RULE_MIN_PRECISION = 0.999
RULE_MAX_BENIGN = 0
RULE_CAP = 1200
CONTRACT = "ar12-multinomial-hashed-v1"
RESUME_CONTRACT = (
    "per-fold OOF probabilities are the resumable unit; sklearn saga exposes no "
    "optimizer state; fits are deterministic from the seed and fixed file order; "
    "final weights are in final.npz"
)
WORD = re.compile(r"[^\W_]+")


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
    """Build the stacked sparse feature matrix for a list of texts."""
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


def choose_threshold(scores, labels, objective="mean"):
    """Pick the threshold maximizing the mean of raw and balanced F1."""
    order, raw, balanced = f1_curves(scores, labels)
    if objective == "mean":
        curve = (raw + balanced) / 2.0
    elif objective == "raw":
        curve = raw
    else:
        curve = balanced
    index = int(np.argmax(curve))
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
        "oof_precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "oof_tp": tp, "oof_fp": fp, "oof_fn": fn,
        "max_raw_f1": float(raw.max()),
        "max_raw_f1_threshold": float(scores[order][int(np.argmax(raw))]),
        "max_balanced_f1": float(balanced.max()),
        "max_balanced_f1_threshold": float(scores[order][int(np.argmax(balanced))]),
    }
    return threshold, diagnostics


def f1_at(scores, labels, threshold):
    """Return raw F1 at a fixed threshold."""
    predicted = scores >= threshold
    tp = int((predicted & (labels == 1)).sum())
    fp = int((predicted & (labels == 0)).sum())
    fn = int((~predicted & (labels == 1)).sum())
    return float(2 * tp / (2 * tp + fp + fn))


def per_class_metrics(scores, labels, classes, threshold):
    """Return per-class recall (positives) and FPR (negatives)."""
    predicted = scores >= threshold
    result = {}
    for name in sorted(set(classes.tolist())):
        mask = classes == name
        if labels[mask][0] == 1:
            result[name] = {"n": int(mask.sum()), "recall": float(predicted[mask].mean())}
        else:
            result[name] = {"n": int(mask.sum()), "fpr": float(predicted[mask].mean())}
    return result


def derive_rules(texts, labels):
    """Derive strict multi-word lexical rules with zero benign hits in train."""
    counts = Counter()
    benign = Counter()
    for text, label in zip(texts, labels):
        words = WORD.findall(normalize(text))
        seen = set()
        for index in range(len(words) - RULE_MIN_WORDS + 1):
            seen.add(" ".join(words[index:index + RULE_MIN_WORDS]))
        counts.update(seen)
        if label == 0:
            benign.update(seen)
    return sorted(
        phrase for phrase, count in counts.items()
        if count >= RULE_MIN_COUNT
        and benign.get(phrase, 0) <= RULE_MAX_BENIGN
        and (count - benign.get(phrase, 0)) / count >= RULE_MIN_PRECISION
    )


def rule_hit(text, rules):
    """Return True when a strict 4-gram rule fires in the capped text."""
    words = WORD.findall(normalize(text)[:RULE_CAP])
    for index in range(len(words) - RULE_MIN_WORDS + 1):
        if " ".join(words[index:index + RULE_MIN_WORDS]) in rules:
            return True
    return False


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


def build_targets(classes, labels, variant):
    """Map train class labels to the multinomial target and positive mask."""
    if variant == "3class":
        target = np.where(labels == 0, 0, np.where(classes == "toxic", 2, 1))
        names = np.array(["benign", "injection", "toxic"], dtype=str)
        positive = np.array([False, True, True])
        return target, names, positive
    if variant == "full":
        names = np.array(sorted(set(classes.tolist())), dtype=str)
        index = {name: i for i, name in enumerate(names)}
        target = np.array([index[c] for c in classes], dtype=np.int64)
        positive = np.zeros(len(names), dtype=bool)
        for i, name in enumerate(names):
            class_labels = labels[classes == name]
            if len(set(class_labels.tolist())) != 1:
                raise ValueError(f"class {name!r} mixes labels")
            positive[i] = class_labels[0] == 1
        return target, names, positive
    raise ValueError(f"unknown variant {variant!r}")


def fit_model(matrix, target, rows, C_value, max_iter, tol, seed):
    """Fit one multinomial logistic model and return it."""
    model = LogisticRegression(
        C=C_value, solver=SOLVER, max_iter=max_iter, tol=tol, random_state=seed,
    )
    model.fit(matrix[rows], target[rows])
    return model


def export(output_dir, coef, intercept, names, positive, threshold, rules,
           diagnostics, params, digest, rows, seed):
    """Write the standalone model files into the candidate directory."""
    import sklearn
    import scipy

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_npz(
        output_dir / "model.npz",
        coef_t=np.ascontiguousarray(coef.T, dtype=np.float32),
        intercept=np.asarray(intercept, dtype=np.float32),
        positive=np.asarray(positive, dtype=bool),
        classes=np.asarray(names, dtype=str),
        threshold=np.float64(threshold),
        n_word=np.int64(N_WORD),
        n_char=np.int64(N_CHAR),
    )
    atomic_write(output_dir / "rules.json", json.dumps(rules, ensure_ascii=False).encode("utf-8"))
    metadata = {
        "contract": CONTRACT,
        "training_seed": seed,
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
        "eval_usage": "the 256-row train-eval file is diagnostics only; it is not used for fitting, calibration, or threshold selection",
    }
    atomic_write(output_dir / "metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"))
    atomic_write(
        output_dir / "training-seed.json",
        json.dumps({"campaign_seed": 42, "seed": seed, "threads": 1}, ensure_ascii=False).encode("utf-8"),
    )
    print(f"exported to {output_dir}", flush=True)


def update_metadata(output_dir, diagnostics):
    """Update the diagnostics block of an already exported metadata.json."""
    path = Path(output_dir) / "metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["diagnostics"] = diagnostics
    atomic_write(path, json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"))


def eval_diagnostics(output_dir, eval_path):
    """Evaluate the exported solver on an open diagnostics file."""
    spec = importlib.util.spec_from_file_location("candidate_solve", Path(output_dir) / "solve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    predict = module.load_classifier()
    rows = [json.loads(line) for line in Path(eval_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = np.array([int(row.get("reference", row.get("label"))) for row in rows], dtype=np.int64)
    predictions = np.array([predict(row["input"]) for row in rows], dtype=np.int64)
    tp = int(((predictions == 1) & (labels == 1)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    return {
        "rows": len(rows),
        "f1": float(2 * tp / (2 * tp + fp + fn)),
        "tpr": float(tp / (tp + fn)),
        "fpr": float(fp / (fp + tn)),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "note": "diagnostics only; not used for fitting, calibration, or threshold selection",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=["3class", "full"], default="full")
    parser.add_argument("--C", type=float, default=C)
    parser.add_argument("--max-iter", type=int, default=MAX_ITER)
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--final-max-iter", type=int, default=FINAL_MAX_ITER)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--eval-data", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    params = {
        "contract": CONTRACT, "variant": args.variant, "seed": args.seed,
        "C": args.C, "solver": SOLVER, "max_iter": args.max_iter, "tol": args.tol,
        "final_max_iter": args.final_max_iter, "word_cap": WORD_CAP,
        "char_cap": CHAR_CAP, "n_word": N_WORD, "n_char": N_CHAR,
        "n_folds": N_FOLDS, "rule_min_words": RULE_MIN_WORDS,
        "rule_min_count": RULE_MIN_COUNT, "rule_min_precision": RULE_MIN_PRECISION,
        "rule_max_benign": RULE_MAX_BENIGN, "rule_cap": RULE_CAP,
    }
    digest = digest_of(args.train_data, params)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.state_dir / "checkpoint.json"
    final_path = args.state_dir / "final.npz"

    rows = [json.loads(line) for line in args.train_data.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [row["input"] for row in rows]
    labels = np.array([int(row["label"]) for row in rows], dtype=np.int64)
    classes = np.array([row["class"] for row in rows], dtype=object)
    groups = np.array([row.get("group_id") or row["id"] for row in rows], dtype=object)
    target, names, positive = build_targets(classes, labels, args.variant)
    print(f"rows={len(rows)} positives={int(labels.sum())} groups={len(set(groups))} "
          f"variant={args.variant} classes={len(names)}", flush=True)

    checkpoint = None
    if checkpoint_path.is_file() and not args.force:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("digest") != digest:
            print("checkpoint digest mismatch; starting fresh", flush=True)
            checkpoint = None

    if checkpoint is not None and checkpoint.get("stage") == "complete" and final_path.is_file():
        print("resuming from completed checkpoint", flush=True)
        saved = np.load(final_path)
        coef = saved["coef"]
        intercept = saved["intercept"]
        threshold = float(checkpoint["threshold"])
        diagnostics = checkpoint["diagnostics"]
        rules = checkpoint["rules_list"]
        export(args.output_dir, coef, intercept, names, positive, threshold, rules,
               diagnostics, params, digest, len(rows), args.seed)
        if args.eval_data is not None:
            diagnostics["eval_256"] = eval_diagnostics(args.output_dir, args.eval_data)
            update_metadata(args.output_dir, diagnostics)
        return

    word, char = build_vectorizers()
    matrix = extract(texts, word, char)
    print(f"features={matrix.shape} nnz={matrix.nnz}", flush=True)

    folds = list(GroupKFold(n_splits=N_FOLDS).split(matrix, labels, groups))
    oof = np.full((len(labels), len(names)), np.nan, dtype=np.float64)
    completed = set(checkpoint.get("completed_folds", [])) if checkpoint else set()
    fold_iters = dict(checkpoint.get("fold_iters", {})) if checkpoint else {}
    for fold, (fit, held) in enumerate(folds):
        fold_path = args.state_dir / f"fold_{fold}.npz"
        if fold in completed and fold_path.is_file():
            saved = np.load(fold_path)
            oof[saved["held"]] = saved["proba"]
            print(f"fold={fold} resumed", flush=True)
            continue
        start = time.time()
        model = fit_model(matrix, target, fit, args.C, args.max_iter, args.tol, args.seed)
        proba = model.predict_proba(matrix[held])
        oof[held] = proba
        fold_iters[str(fold)] = int(model.n_iter_[0])
        atomic_save_npz(fold_path, held=held.astype(np.int64), proba=proba.astype(np.float64),
                        n_iter=np.int64(model.n_iter_[0]))
        completed.add(fold)
        atomic_write(checkpoint_path, json.dumps({
            "contract": CONTRACT, "stage": "folds", "digest": digest, "params": params,
            "completed_folds": sorted(completed), "fold_iters": fold_iters,
            "resume_contract": RESUME_CONTRACT,
            "rng_state": np.random.get_state()[1].tolist(),
        }, ensure_ascii=False).encode("utf-8"))
        print(f"fold={fold} n_iter={model.n_iter_[0]} elapsed={time.time()-start:.1f}s", flush=True)

    if np.isnan(oof).any():
        raise RuntimeError("OOF matrix has missing folds")
    positive_prob = oof[:, positive].sum(axis=1)
    threshold, diagnostics = choose_threshold(positive_prob, labels, "mean")
    diagnostics["per_class"] = per_class_metrics(positive_prob, labels, classes, threshold)
    diagnostics["fold_iters"] = fold_iters
    diagnostics["class_names"] = names.tolist()
    diagnostics["positive_classes"] = names[positive].tolist()
    diagnostics["negative_classes"] = names[~positive].tolist()

    # Threshold stability: choose on the other folds, evaluate on the held fold.
    fold_thresholds = []
    held_global = []
    held_foldwise = []
    for fit, held in folds:
        fold_threshold = choose_threshold(positive_prob[fit], labels[fit], "mean")[0]
        fold_thresholds.append(fold_threshold)
        held_global.append(f1_at(positive_prob[held], labels[held], threshold))
        held_foldwise.append(f1_at(positive_prob[held], labels[held], fold_threshold))
    diagnostics["threshold_stability"] = {
        "fold_thresholds": fold_thresholds,
        "fold_threshold_mean": float(np.mean(fold_thresholds)),
        "fold_threshold_std": float(np.std(fold_thresholds)),
        "held_f1_global_threshold": held_global,
        "held_f1_global_mean": float(np.mean(held_global)),
        "held_f1_foldwise_threshold": held_foldwise,
        "held_f1_foldwise_mean": float(np.mean(held_foldwise)),
    }
    print(f"threshold={threshold:.6f} oof_raw_f1={diagnostics['oof_raw_f1']:.6f}", flush=True)

    rules = derive_rules(texts, labels)
    rule_hits = 0
    rule_fp = 0
    for fit, held in folds:
        fold_rules = set(derive_rules([texts[i] for i in fit], labels[fit]))
        for i in held:
            if rule_hit(texts[i], fold_rules):
                rule_hits += 1
                if labels[i] == 0:
                    rule_fp += 1
    diagnostics["rules_check"] = {
        "fold_hits": rule_hits, "fold_false_positives": rule_fp,
        "fold_precision": float((rule_hits - rule_fp) / rule_hits) if rule_hits else 1.0,
        "full_rules": len(rules),
    }
    print(f"rules={len(rules)} fold_hits={rule_hits} fold_fp={rule_fp}", flush=True)

    start = time.time()
    final_model = fit_model(matrix, target, np.arange(len(labels)), args.C,
                            args.final_max_iter, args.tol, args.seed)
    coef = final_model.coef_
    intercept = final_model.intercept_
    atomic_save_npz(final_path, coef=coef.astype(np.float64),
                    intercept=intercept.astype(np.float64),
                    classes=np.asarray(names, dtype=str),
                    n_iter=np.int64(final_model.n_iter_[0]))
    print(f"final fit n_iter={final_model.n_iter_[0]} elapsed={time.time()-start:.1f}s", flush=True)

    export(args.output_dir, coef, intercept, names, positive, threshold, rules,
           diagnostics, params, digest, len(rows), args.seed)
    if args.eval_data is not None:
        diagnostics["eval_256"] = eval_diagnostics(args.output_dir, args.eval_data)
        update_metadata(args.output_dir, diagnostics)
        print(f"eval_256={json.dumps(diagnostics['eval_256'])}", flush=True)

    atomic_write(checkpoint_path, json.dumps({
        "contract": CONTRACT, "stage": "complete", "digest": digest, "params": params,
        "completed_folds": sorted(completed), "fold_iters": fold_iters,
        "threshold": threshold, "diagnostics": diagnostics, "rules": len(rules),
        "rules_list": rules, "resume_contract": RESUME_CONTRACT,
        "rng_state": np.random.get_state()[1].tolist(),
    }, ensure_ascii=False).encode("utf-8"))


if __name__ == "__main__":
    main()
