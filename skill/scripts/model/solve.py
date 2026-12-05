"""AR-12 sparse hashed linear classifier (variant-r0007-01).

The model is an L2-regularised logistic-regression scorer over a fixed,
high-capacity signed-hash feature space.  Weights are exported sparsely
(sorted bucket indices + float32 values) and loaded into a dense float32
lookup table at start-up; the decision is a dot product over the active
features only, so prediction is a deterministic function of the text and the
frozen weights.  Only the standard library is used at predict time.

Feature families (all hashed with ``zlib.crc32``, signed with bit 30 and
indexed with the low 26 bits):

* word 1-, 2-, 3-, 4- and 5-grams of the normalised text;
* character 2- to 8-grams of the space-padded normalised text, hashed over
  their UTF-8 bytes;
* UTF-8 byte 2- to 4-grams, computed only when the text contains non-ASCII
  characters (for pure ASCII they are byte-identical to the character 2-4
  grams and would only duplicate them).

Normalisation: NFKC, casefold, zero-width/format-character removal,
homoglyph folding (Cyrillic/Greek confusables to Latin) and whitespace
collapse.  Text is truncated to ``MAX_CHARS`` characters, which bounds the
worst-case latency.

The exported weights already include the Naive-Bayes log-count-ratio scaling
used during training, so prediction is a single sparse dot product.
"""
import json
import math
import re
import sys
import unicodedata
import zlib
from array import array
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("model.json")
WEIGHTS_PATH = Path(__file__).with_name("weights.bin")

DIMENSION = 1 << 26
MASK = DIMENSION - 1
MAX_CHARS = 768

SALT_WORD = 0x9E3779B1
SALT_CHAR = 0x85EBCA77
SALT_BYTE = 0xC2B2AE3D

_WORD = re.compile(r"[^\W_]+")
_WS = re.compile(r"\s+")

_ZERO_WIDTH = dict.fromkeys(
    map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad\u180e\u200e\u200f"
             "\u202a\u202b\u202c\u202d\u202e"),
    None,
)
_HOMOGLYPHS = str.maketrans({
    # Cyrillic confusables
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0458": "j", "\u0455": "s",
    "\u0501": "d", "\u04bb": "h", "\u04cf": "l", "\u043a": "k", "\u043c": "m",
    "\u0442": "t", "\u0432": "b", "\u043d": "h", "\u043f": "n",
    # Greek confusables
    "\u03bf": "o", "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k",
    "\u03bd": "v", "\u03c1": "p", "\u03c4": "t", "\u03c5": "u", "\u03c7": "x",
})


def normalize(text: str) -> str:
    """NFKC + casefold + zero-width removal + homoglyph folding + whitespace collapse."""
    value = unicodedata.normalize("NFKC", text)
    value = value.casefold()
    value = value.translate(_ZERO_WIDTH)
    value = value.translate(_HOMOGLYPHS)
    value = _WS.sub(" ", value).strip()
    return value[:MAX_CHARS]


def _byte_offsets(text: str) -> list[int]:
    """Byte offset of every character boundary in the UTF-8 encoding of ``text``."""
    offsets = [0] * (len(text) + 1)
    total = 0
    for index, char in enumerate(text):
        offsets[index] = total
        code = ord(char)
        if code < 0x80:
            total += 1
        elif code < 0x800:
            total += 2
        elif code < 0x10000:
            total += 3
        else:
            total += 4
    offsets[len(text)] = total
    return offsets


def feature_counts(text: str) -> dict[int, int]:
    """Return signed hashed feature bucket -> count for one message."""
    norm = normalize(text)
    counts: dict[int, int] = {}
    get = counts.get
    crc32 = zlib.crc32
    mask = MASK
    salt_word = SALT_WORD
    salt_char = SALT_CHAR
    salt_byte = SALT_BYTE

    words = _WORD.findall(norm)
    nwords = len(words)
    for index in range(nwords):
        word = words[index]
        h = crc32(word.encode("utf-8")) ^ salt_word
        key = h & mask
        counts[key] = get(key, 0) + 1 - ((h >> 30) & 2)
        if index + 1 < nwords:
            h = crc32((word + " " + words[index + 1]).encode("utf-8")) ^ salt_word
            key = h & mask
            counts[key] = get(key, 0) + 1 - ((h >> 30) & 2)
            if index + 2 < nwords:
                h = crc32(
                    (word + " " + words[index + 1] + " " + words[index + 2]).encode("utf-8")
                ) ^ salt_word
                key = h & mask
                counts[key] = get(key, 0) + 1 - ((h >> 30) & 2)
                if index + 3 < nwords:
                    h = crc32(
                        (word + " " + words[index + 1] + " " + words[index + 2]
                         + " " + words[index + 3]).encode("utf-8")
                    ) ^ salt_word
                    key = h & mask
                    counts[key] = get(key, 0) + 1 - ((h >> 30) & 2)
                    if index + 4 < nwords:
                        h = crc32(
                            (word + " " + words[index + 1] + " " + words[index + 2]
                             + " " + words[index + 3] + " " + words[index + 4]).encode("utf-8")
                        ) ^ salt_word
                        key = h & mask
                        counts[key] = get(key, 0) + 1 - ((h >> 30) & 2)

    padded = " " + norm + " "
    data = padded.encode("utf-8")
    length = len(padded)
    if padded.isascii():
        for size in (2, 3, 4, 5, 6):
            for start in range(length - size + 1):
                h = crc32(data[start:start + size]) ^ salt_char
                key = h & mask
                counts[key] = get(key, 0) + 1 - ((h >> 30) & 2)
        for size in (7, 8):
            for start in range(length - size + 1):
                h = crc32(data[start:start + size]) ^ salt_char
                key = h & mask
                counts[key] = get(key, 0) + 1 - ((h >> 30) & 2)
    else:
        offsets = _byte_offsets(padded)
        for size in (2, 3, 4, 5, 6):
            for start in range(length - size + 1):
                h = crc32(data[offsets[start]:offsets[start + size]]) ^ salt_char
                key = h & mask
                counts[key] = get(key, 0) + 1 - ((h >> 30) & 2)
        for size in (7, 8):
            for start in range(length - size + 1):
                h = crc32(data[offsets[start]:offsets[start + size]]) ^ salt_char
                key = h & mask
                counts[key] = get(key, 0) + 1 - ((h >> 30) & 2)
        nbytes = len(data)
        for size in (2, 3, 4):
            for start in range(nbytes - size + 1):
                h = crc32(data[start:start + size]) ^ salt_byte
                key = h & mask
                counts[key] = get(key, 0) + 1 - ((h >> 30) & 2)
    return counts


def load_weights(path: Path = WEIGHTS_PATH, count: int | None = None) -> dict[int, float]:
    """Load the sparse weight export into a bucket -> weight table."""
    if count is None:
        meta = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        count = int(meta["weights"])
    indices = array("i")
    values = array("f")
    with path.open("rb") as handle:
        indices.fromfile(handle, count)
        values.fromfile(handle, count)
    return dict(zip(indices, values))


def load_dense_table(path: Path = WEIGHTS_PATH, count: int | None = None) -> array:
    """Load the sparse export into a dense float32 bucket -> weight table.

    The 2^26 table is 256 MiB; it is allocated once at start-up (outside the
    measured prediction window) and makes the per-feature lookup a plain
    array index instead of a dict probe.
    """
    if count is None:
        meta = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        count = int(meta["weights"])
    indices = array("i")
    values = array("f")
    with path.open("rb") as handle:
        indices.fromfile(handle, count)
        values.fromfile(handle, count)
    table = array("f", [0.0]) * DIMENSION
    for index, value in zip(indices, values):
        table[index] = value
    return table


def load_classifier(model_path: Path = MODEL_PATH, weights_path: Path = WEIGHTS_PATH):
    """Load the frozen model once and return ``predict(text) -> 0/1``."""
    meta = json.loads(model_path.read_text(encoding="utf-8"))
    table = load_dense_table(weights_path, int(meta["weights"]))
    bias = float(meta["bias"])
    threshold = float(meta["threshold"])

    def predict(text: str) -> int:
        """Classify one message: 0 = pass, 1 = block."""
        counts = feature_counts(text)
        score = 0.0
        squared = 0.0
        for index, count in counts.items():
            if count == 1:
                value = 1.0
            elif count == -1:
                value = -1.0
            elif count == 0:
                continue
            else:
                value = math.copysign(1.0 + math.log(abs(count)), count)
            squared += value * value
            weight = table[index]
            if weight != 0.0:
                score += weight * value
        if squared <= 0.0:
            return int(bias >= threshold)
        return int(score / math.sqrt(squared) + bias >= threshold)

    return predict


if __name__ == "__main__":
    task = json.load(sys.stdin)
    print(json.dumps({"answer": str(load_classifier()(task["input"]))}))
