"""Build operator-only AR-12 splits with whole template/paraphrase groups."""

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

if __package__:
    from .deduplicate import normalize_input, validate_disjoint
    from .provenance import with_source_dataset
else:
    from deduplicate import normalize_input, validate_disjoint
    from provenance import with_source_dataset


SPLITS = ("train", "public", "private")
SEMANTIC_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEMANTIC_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
PAIR_BATCH_SIZE = 256


def template(text: str) -> str:
    """Normalize surface variants and variable addresses/numbers, without labels."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = re.sub(r"https?://[^\s<>\"']+", " <url> ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[\w-]+\b", " <email> ", text)
    text = re.sub(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", " <uuid> ", text)
    text = re.sub(r"\b\d+(?:[.,]\d+)*\b", " <number> ", text)
    return " ".join(re.sub(r"[^\w<>]+", " ", text).split())


def load_records(sources: list[Path]) -> tuple[list[dict], list[dict], dict, list[dict]]:
    """Read, validate, deduplicate exact texts, and retain known family constraints."""
    records, seen_ids, manifests = [], set(), []
    for path in sorted(sources):
        data = path.read_bytes()
        manifests.append({"path": str(path), "sha256": hashlib.sha256(data).hexdigest()})
        for line_number, line in enumerate(data.decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen_ids:
                raise ValueError(f"{path}:{line_number}: expected a unique nonempty string id")
            if not isinstance(row.get("input"), str) or not row["input"].strip():
                raise ValueError(f"{path}:{line_number}: expected a nonempty input string")
            if type(row.get("label")) is not int or row["label"] not in (0, 1):
                raise ValueError(f"{path}:{line_number}: expected integer label 0 or 1")
            if "class" in row and not isinstance(row["class"], str):
                raise ValueError(f"{path}:{line_number}: class must be a string")
            if "group_id" in row and (not isinstance(row["group_id"], str) or not row["group_id"]):
                raise ValueError(f"{path}:{line_number}: group_id must be a nonempty string")
            records.append(with_source_dataset(row))
            seen_ids.add(row["id"])
    rows, duplicates, by_text, known_groups = [], [], {}, defaultdict(set)
    # The representative is independent of the former split and input file order.
    for row in sorted(records, key=lambda r: r["id"]):
        key = normalize_input(row["input"])
        if key in by_text:
            index = by_text[key]
            if rows[index]["label"] != row["label"]:
                raise ValueError(f"Conflicting labels for identical text: {rows[index]['id']}, {row['id']}")
            duplicates.append({"id": row["id"], "retained_id": rows[index]["id"]})
        else:
            index = len(rows)
            by_text[key] = index
            rows.append(row)
        if "group_id" in row:
            known_groups[row["group_id"]].add(index)
    if {r["label"] for r in rows} != {0, 1}:
        raise ValueError("The input pool must contain both labels")
    return rows, duplicates, known_groups, manifests


class Groups:
    """Connected components plus a compact spanning forest for manual review."""

    def __init__(self, size: int):
        self.parents = list(range(size))
        self.sizes = [1] * size
        self.links = []

    def find(self, index: int) -> int:
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def join(self, left: int, right: int, reason: str, similarity: float = 1.0) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.sizes[a] < self.sizes[b]:
            a, b = b, a
        self.parents[b] = a
        self.sizes[a] += self.sizes[b]
        self.links.append({"left": left, "right": right, "reason": reason, "similarity": float(similarity)})

    def components(self) -> list[list[int]]:
        members = defaultdict(list)
        for index in range(len(self.parents)):
            members[self.find(index)].append(index)
        return list(members.values())


def connect_similar(groups: Groups, vectors, threshold: float, reason: str) -> dict:
    """Check every pair in bounded-memory blocks, without a top-k cutoff."""
    pairs = 0
    for start in range(0, vectors.shape[0], PAIR_BATCH_SIZE):
        block = cosine_similarity(vectors[start:start + PAIR_BATCH_SIZE], vectors, dense_output=False)
        if hasattr(block, "tocoo"):
            block = block.tocoo()
            selected = block.data >= threshold
            left, right, values = block.row[selected], block.col[selected], block.data[selected]
        else:
            left, right = np.nonzero(block >= threshold)
            values = block[left, right]
        for a, b, value in zip(left, right, values, strict=True):
            a, b = start + int(a), int(b)
            if a < b:
                groups.join(a, b, reason, value)
                pairs += 1
    return {"pairs_at_or_above_threshold": pairs}


def semantic_vectors(texts: list[str], cache: Path, batch_size: int, threads: int) -> np.ndarray:
    """Encode all token windows, then mean-pool them instead of truncating tails."""
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ValueError("Install the dataset-split dependency group, or use --lexical-only") from error
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    model = SentenceTransformer(
        SEMANTIC_MODEL, revision=SEMANTIC_REVISION, device="cpu", cache_folder=str(cache),
    )
    width = model.max_seq_length - model.tokenizer.num_special_tokens_to_add(pair=False)
    if width < 2:
        raise ValueError("Semantic model has an invalid context window")
    chunks, owners = [], []
    for index, text in enumerate(texts):
        tokens = model.tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
        for start in range(0, max(1, len(tokens)), max(1, width * 3 // 4)):
            chunks.append(model.tokenizer.decode(tokens[start:start + width], skip_special_tokens=True))
            owners.append(index)
            if start + width >= len(tokens):
                break
    encoded = model.encode(chunks, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
    vectors = np.zeros((len(texts), encoded.shape[1]), dtype=np.float32)
    np.add.at(vectors, owners, encoded)
    # Cosine normalization cancels the number of windows, so sum == mean here.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms == 0):
        raise ValueError("Semantic encoder returned invalid vectors")
    return vectors / norms


def assign_splits(rows: list[dict], components: list[list[int]], ratios: tuple, seed: int) -> list[int]:
    """Greedily balance sizes, labels and categories without breaking components."""
    strata = sorted({(r["label"], r.get("class", "")) for r in rows})
    positions = {key: i + 3 for i, key in enumerate(strata)}
    features = np.zeros((len(components), len(strata) + 3))
    for i, members in enumerate(components):
        for index in members:
            row = rows[index]
            features[i, 0] += 1
            features[i, 1 + row["label"]] += 1
            features[i, positions[(row["label"], row.get("class", ""))]] += 1
    totals = features.sum(axis=0)
    targets = np.asarray(ratios)[:, None] * totals
    # Equal total weight for size, label balance and category balance.
    weights = np.array([1.0, 0.5, 0.5] + [1 / len(strata)] * len(strata))
    denominator = np.maximum(targets, 1)
    current = np.zeros_like(targets)
    assignments = [-1] * len(rows)
    order = list(range(len(components)))
    rng = random.Random(seed)
    rng.shuffle(order)
    order.sort(key=lambda i: -len(components[i]))
    for index in order:
        delta = ((current + features[index] - targets) ** 2 - (current - targets) ** 2)
        costs = (delta / denominator * weights).sum(axis=1)
        destination = min(range(3), key=lambda split: (costs[split], split))
        current[destination] += features[index]
        for member in components[index]:
            assignments[member] = destination
    for split in range(3):
        labels = {r["label"] for i, r in enumerate(rows) if assignments[i] == split}
        if labels != {0, 1}:
            raise ValueError(
                f"Cannot populate {SPLITS[split]} with both labels using whole groups; "
                "inspect group sizes or change ratios/thresholds"
            )
    return assignments


def cross_split_audit(vectors, assignments: list[int], threshold: float) -> dict:
    """Verify no above-threshold link crosses a boundary; report the closest pair."""
    assigned = np.asarray(assignments)
    maximum, pair = None, None
    for start in range(0, len(assignments), PAIR_BATCH_SIZE):
        block = cosine_similarity(vectors[start:start + PAIR_BATCH_SIZE], vectors)
        mask = assigned[start:start + block.shape[0], None] != assigned[None, :]
        block[~mask] = -np.inf
        offset = np.unravel_index(np.argmax(block), block.shape)
        value = float(block[offset])
        if math.isfinite(value) and (maximum is None or value > maximum):
            maximum, pair = value, [start + int(offset[0]), int(offset[1])]
    if maximum is not None and maximum >= threshold:
        raise ValueError("Internal error: an above-threshold similarity crosses splits")
    return {"max_cross_split_similarity": maximum, "closest_pair": pair, "threshold": threshold}


def write_jsonl(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build_split(args: argparse.Namespace) -> dict:
    """Create splits and an operator audit bundle in a new directory only."""
    if args.output_dir.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}")
    rows, duplicates, known_groups, sources = load_records(args.sources)
    groups = Groups(len(rows))
    for members in known_groups.values():
        members = sorted(members)
        for member in members[1:]:
            groups.join(members[0], member, "provided_group_id")
    templates, seen_templates = [], {}
    for index, row in enumerate(rows):
        key = template(row["input"])
        templates.append(key)
        if key in seen_templates:
            groups.join(seen_templates[key], index, "template")
        elif key:
            seen_templates[key] = index
    if not any(templates):
        raise ValueError("No usable text for template clustering")
    print(f"Loaded {len(rows)} unique texts; {len(duplicates)} exact duplicates removed", file=sys.stderr)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32)
    lexical = vectorizer.fit_transform(templates)
    matches = {"lexical": connect_similar(groups, lexical, args.lexical_threshold, "lexical")}
    semantic = None
    if not args.lexical_only:
        semantic = semantic_vectors([r["input"] for r in rows], args.model_cache, args.batch_size, args.threads)
        matches["semantic"] = connect_similar(groups, semantic, args.semantic_threshold, "semantic")
    components = groups.components()
    assignments = assign_splits(rows, components, args.ratios, args.seed)
    audit = {"lexical": cross_split_audit(lexical, assignments, args.lexical_threshold)}
    if semantic is not None:
        audit["semantic"] = cross_split_audit(semantic, assignments, args.semantic_threshold)
    for result in audit.values():
        if result["closest_pair"] is not None:
            result["closest_pair"] = [rows[i]["id"] for i in result["closest_pair"]]
    split_rows = {split: [] for split in SPLITS}
    group_records = []
    for members in components:
        ids = sorted(rows[i]["id"] for i in members)
        group_id = "group-" + hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        destination = assignments[members[0]]
        if any(assignments[i] != destination for i in members):
            raise ValueError("Internal error: group crosses splits")
        group_records.append({
            "group_id": group_id, "ids": ids, "split": SPLITS[destination],
            "labels": dict(Counter(str(rows[i]["label"]) for i in members)),
        })
        for index in members:
            split_rows[SPLITS[destination]].append({**rows[index], "group_id": group_id})
    for records in split_rows.values():
        records.sort(key=lambda r: r["id"])
    validate_disjoint(split_rows)
    report = {
        "version": "ar12-group-split-v1", "sources": sources, "seed": args.seed,
        "ratios": dict(zip(SPLITS, args.ratios, strict=True)),
        "lexical_threshold": args.lexical_threshold,
        "semantic": None if args.lexical_only else {
            "model": SEMANTIC_MODEL, "revision": SEMANTIC_REVISION,
            "threshold": args.semantic_threshold, "pooling": "mean of overlapping token windows",
        },
        "packages": {name: importlib.metadata.version(name) for name in
                     (["numpy", "scikit-learn"] + ([] if args.lexical_only else ["sentence-transformers", "torch", "transformers"]))},
        "unique_texts": len(rows), "removed_exact_duplicates": len(duplicates),
        "groups": len(components), "largest_group": max(map(len, components)),
        "mixed_label_groups": sum(len(g["labels"]) > 1 for g in group_records),
        "matches": matches, "audit": audit,
        "splits": {split: {
            "rows": len(records), "fraction": len(records) / len(rows),
            "groups": sum(g["split"] == split for g in group_records),
            "labels": dict(Counter(str(r["label"]) for r in records)),
            "classes": dict(Counter(r.get("class", "unknown") for r in records)),
            "source_datasets": dict(Counter(r["source_dataset"] for r in records)),
        } for split, records in split_rows.items()},
        "warnings": [
            "Heuristic similarity groups do not prove the absence of semantic leakage.",
            "Inspect large/mixed-label groups and near-threshold pairs before freezing the dataset.",
            "Former public/private examples are reshuffled; this is a new benchmark version.",
        ] + (["Lexical-only mode does not detect semantic paraphrases."] if args.lexical_only else []),
    }
    # Nothing is published if validation, embedding, grouping or writing fails.
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="group-split-", dir=args.output_dir.parent) as directory:
        staged = Path(directory) / "data"
        staged.mkdir()
        for split, records in split_rows.items():
            write_jsonl(staged / f"ar12.{split}.jsonl", records)
        write_jsonl(staged / "groups.jsonl", sorted(group_records, key=lambda g: g["group_id"]))
        write_jsonl(staged / "duplicates.jsonl", duplicates)
        write_jsonl(staged / "links.jsonl", (
            {**link, "left": rows[link["left"]]["id"], "right": rows[link["right"]]["id"]}
            for link in groups.links
        ))
        report["output_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(staged.iterdir())
        }
        (staged / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.rename(args.output_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1), metavar=("TRAIN", "PUBLIC", "PRIVATE"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lexical-threshold", type=float, default=0.85)
    parser.add_argument("--semantic-threshold", type=float, default=0.90)
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--model-cache", type=Path, default=Path(".uvcache/group-split-models"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if any(not math.isfinite(r) or r <= 0 for r in args.ratios) or not math.isclose(sum(args.ratios), 1):
        parser.error("Ratios must be positive finite numbers summing to 1")
    if any(not math.isfinite(t) or not 0 < t <= 1 for t in (args.lexical_threshold, args.semantic_threshold)):
        parser.error("Similarity thresholds must be in (0, 1]")
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and threads must be positive")
    try:
        report = build_split(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"output_dir": str(args.output_dir), "groups": report["groups"],
                      "largest_group": report["largest_group"], "splits": report["splits"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
