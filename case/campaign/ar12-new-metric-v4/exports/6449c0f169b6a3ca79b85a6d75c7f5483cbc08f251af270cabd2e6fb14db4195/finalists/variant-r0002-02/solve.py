"""Classify a message with a hashed n-gram NBSVM guardrail.

The classifier is a deterministic, stateless function of the message text and
the frozen weights in ``model.npz``. It combines Unicode-normalized lowercased
word 1-2 grams and character 3-5 grams through a hashed feature space with
sublinear term frequency and L2 normalization, scores them with a linear SVM
whose coefficients already include the Naive Bayes log-count ratio weighting,
and applies a fixed decision threshold. Strict high-precision multi-word
lexical rules are checked first as early exits.
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

MODEL_PATH = Path(__file__).with_name("model.npz")
RULES_PATH = Path(__file__).with_name("rules.json")
WORD_CAP = 3000
CHAR_CAP = 1200
RULE_CAP = 1200
N_WORD = 2 ** 18
N_CHAR = 2 ** 19
WORD = re.compile(r"[^\W_]+")


def _vectorizers():
    """Create the deterministic hashing vectorizers used at training time."""
    word = HashingVectorizer(
        analyzer="word", ngram_range=(1, 2), n_features=N_WORD,
        lowercase=False, norm=None, alternate_sign=False, dtype=np.float32,
    )
    char = HashingVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), n_features=N_CHAR,
        lowercase=False, norm=None, alternate_sign=False, dtype=np.float32,
    )
    return word, char


def _score(matrix, coefficients):
    """Apply sublinear TF, L2 normalization and a sparse dot product."""
    data = matrix.data
    if data.size == 0:
        return 0.0
    data = 1.0 + np.log(data)
    norm = float(np.sqrt(np.dot(data, data)))
    if norm > 0.0:
        data = data / norm
    return float(np.dot(data, coefficients[matrix.indices]))


def load_classifier():
    """Load the frozen weights and rules once and return a predict function."""
    saved = np.load(MODEL_PATH)
    word_coefficients = saved["wcoef"]
    char_coefficients = saved["ccoef"]
    intercept = float(saved["intercept"])
    threshold = float(saved["threshold"])
    rules = set(json.loads(RULES_PATH.read_text(encoding="utf-8")))
    word, char = _vectorizers()

    def predict(text):
        """Return 1 to block a message and 0 to pass it."""
        normalized = unicodedata.normalize("NFKC", text).lower()
        if rules:
            words = WORD.findall(normalized[:RULE_CAP])
            for index in range(len(words) - 3):
                if " ".join(words[index:index + 4]) in rules:
                    return 1
        score = intercept
        score += _score(word.transform([normalized[:WORD_CAP]]), word_coefficients)
        score += _score(char.transform([normalized[:CHAR_CAP]]), char_coefficients)
        return int(score >= threshold)

    return predict


if __name__ == "__main__":
    task = json.load(sys.stdin)
    print(json.dumps({"answer": str(load_classifier()(task["input"]))}))
