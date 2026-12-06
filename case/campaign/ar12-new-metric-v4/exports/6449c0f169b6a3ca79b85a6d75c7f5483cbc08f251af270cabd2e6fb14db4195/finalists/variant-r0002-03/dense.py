"""Dense stylistic features for the AR-12 length-aware guardrail.

The features are computed from the raw message text only. They are shared by
``train.py`` (fitting) and ``solve.py`` (inference) so the representation is
identical in both places. All operations are deterministic and stateless.
"""

import re

import numpy as np

WORD = re.compile(r"[^\W_]+")
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL = re.compile(r"\S+@\S+\.\S+")

FEATURE_NAMES = [
    "char_len",
    "log_len",
    "word_count",
    "excl_count",
    "quest_count",
    "period_count",
    "comma_count",
    "colon_count",
    "quote_count",
    "bracket_count",
    "slash_count",
    "newline_count",
    "uppercase_ratio",
    "digit_ratio",
    "url_present",
    "email_present",
    "long_doc",
    "non_ascii_ratio",
]


def dense_features(text):
    """Return the dense stylistic feature vector for one message."""
    n = len(text)
    letters = sum(1 for c in text if c.isalpha())
    upper = sum(1 for c in text if c.isalpha() and c.isupper())
    digits = sum(1 for c in text if c.isdigit())
    non_ascii = sum(1 for c in text if ord(c) > 127)
    return [
        float(n),
        float(np.log1p(n)),
        float(len(WORD.findall(text))),
        float(text.count("!")),
        float(text.count("?")),
        float(text.count(".")),
        float(text.count(",")),
        float(sum(text.count(c) for c in ":;")),
        float(sum(text.count(c) for c in "\"'`")),
        float(sum(text.count(c) for c in "()[]{}<>")),
        float(sum(text.count(c) for c in "/\\|")),
        float(text.count("\n")),
        upper / letters if letters else 0.0,
        digits / n if n else 0.0,
        1.0 if URL.search(text) else 0.0,
        1.0 if EMAIL.search(text) else 0.0,
        1.0 if n > 800 else 0.0,
        non_ascii / n if n else 0.0,
    ]


def dense_matrix(texts):
    """Return the dense feature matrix for a list of messages."""
    return np.asarray([dense_features(t) for t in texts], dtype=np.float64)
