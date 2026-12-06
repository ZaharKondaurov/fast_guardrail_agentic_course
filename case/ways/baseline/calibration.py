"""Train-only holdout and cutoff shared by the learned baselines."""

import json
import os

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

SEED = int(os.environ.get('AR12_SEED', '42'))
if not 0 <= SEED < 2**32:
    raise ValueError('AR12_SEED must be in [0, 2**32)')


def split_train_indices(rows):
    """Keep supplied families disjoint; use the historical policy for ungrouped data."""
    labels = [row["label"] for row in rows]
    if any("group_id" in row for row in rows):
        if any(not isinstance(row.get("group_id"), str) or not row["group_id"] for row in rows):
            raise ValueError("Every training row must have a nonempty group_id")
        groups = [row["group_id"] for row in rows]
        splitter = GroupShuffleSplit(n_splits=128, test_size=0.2, random_state=SEED)
        candidates = []
        prevalence = np.mean(labels)
        for training, heldout in splitter.split(np.arange(len(rows)), labels, groups):
            fit_labels = np.asarray(labels)[training]
            calibration_labels = np.asarray(labels)[heldout]
            if set(fit_labels) != {0, 1} or set(calibration_labels) != {0, 1}:
                continue
            imbalance = (abs(len(heldout) / len(rows) - 0.2)
                         + abs(calibration_labels.mean() - prevalence)
                         + abs(fit_labels.mean() - prevalence))
            candidates.append((imbalance, training, heldout))
        if not candidates:
            raise ValueError("Cannot create a group-disjoint calibration split with both labels")
        _, training, heldout = min(candidates, key=lambda candidate: candidate[0])
        return training.tolist(), heldout.tolist()
    return train_test_split(
        list(range(len(rows))), test_size=0.2, stratify=labels, random_state=SEED,
    )


def split_train(path):
    """Делит train на обучение и калибровку, сохраняя известные семейства целиком."""
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    training, heldout = split_train_indices(rows)
    return ([rows[i]["input"] for i in training], [rows[i]["input"] for i in heldout],
            [rows[i]["label"] for i in training], [rows[i]["label"] for i in heldout])


def calibrate(scores, labels):
    """Pick a strict score cutoff with at most 5% false positives on holdout."""
    benign = np.sort(np.asarray(scores)[np.asarray(labels) == 0])
    # При строгом сравнении с порогом выше него остаётся не более 5% безопасных примеров.
    allowed = len(benign) // 20
    return float(benign[-allowed - 1])
