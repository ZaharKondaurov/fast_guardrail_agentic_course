"""Import a pinned yanismiraoui/prompt_injections_v2 snapshot into the AR-12 pool."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

if __package__:
    from .deduplicate import validate_disjoint
else:
    from deduplicate import validate_disjoint


DATASET = "yanismiraoui/prompt_injections_v2"
REVISION = "adc779eb42f42bc7dbbe14c767b5ed1d9d50800d"


def convert_rows(rows, split: str) -> list[dict]:
    """Keep upstream 0/1 labels and provenance; technique becomes the AR-12 class."""
    converted = []
    for index, row in enumerate(rows):
        required = ("text", "label", "technique", "language", "source")
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in required):
            raise ValueError(f"{split}:{index}: missing or empty required CSV field")
        if row["label"] not in ("0", "1"):
            raise ValueError(f"{split}:{index}: expected label 0 (benign) or 1 (injection)")
        converted.append({
            "id": f"yanismiraoui-v2-{split}-{index}", "input": row["text"],
            "label": int(row["label"]), "class": row["technique"],
            "language": row["language"], "source_version": row["source"],
            "source_dataset": DATASET, "source_split": split,
        })
    if not converted:
        raise ValueError(f"Empty upstream split: {split}")
    return converted


def import_dataset(output: Path, cache: Path, revision: str) -> dict:
    """Download source CSVs and publish a new pool and its import manifest together."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Use a full Hugging Face commit SHA for --revision")
    from huggingface_hub import hf_hub_download

    downloaded = {
        filename: Path(hf_hub_download(DATASET, filename, repo_type="dataset",
                                      revision=revision, cache_dir=str(cache)))
        for filename in ("data/train.csv", "data/test.csv", "README.md", "LICENSE")
    }
    records, counts = [], {}
    for split in ("train", "test"):
        with downloaded[f"data/{split}.csv"].open(encoding="utf-8", newline="") as stream:
            converted = convert_rows(csv.DictReader(stream), split)
        records.extend(converted)
        counts[split] = len(converted)
    report = {
        "dataset": DATASET, "revision": revision, "source_splits": counts,
        "rows": len(records), "label_mapping": {"0": "benign", "1": "injection"},
        "labels": dict(Counter(str(row["label"]) for row in records)),
        "classes": dict(Counter(row["class"] for row in records)),
        "languages": dict(Counter(row["language"] for row in records)),
        "source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for name, path in downloaded.items()},
        "upstream_split_policy": "Pool both upstream splits; regroup jointly with the existing AR-12 pool.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="import-v2-", dir=output.parent) as directory:
        staged = Path(directory) / "data"
        staged.mkdir()
        for name, path in downloaded.items():
            destination = staged / "upstream" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
        pool = staged / "source.jsonl"
        with pool.open("x", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        report["output_sha256"] = {pool.name: hashlib.sha256(pool.read_bytes()).hexdigest()}
        (staged / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return report


def export_original_splits(source: Path, output: Path) -> dict:
    """Export the verified original CSV train/test, without regrouping or resampling."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    imported = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if imported["dataset"] != DATASET:
        raise ValueError("Expected a prompt_injections_v2 import manifest")
    splits = {}
    for split in ("train", "test"):
        name = f"data/{split}.csv"
        path = source / "upstream" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != imported["source_sha256"][name]:
            raise ValueError(f"Upstream CSV changed: {path}")
        with path.open(encoding="utf-8", newline="") as stream:
            splits[split] = convert_rows(csv.DictReader(stream), split)
        if len(splits[split]) != imported["source_splits"][split]:
            raise ValueError(f"Upstream row count changed: {split}")
    validate_disjoint(splits)
    report = {
        "dataset": DATASET, "revision": imported["revision"],
        "import_directory": str(source.resolve()), "source_sha256": imported["source_sha256"],
        "split_policy": "Original upstream train/test; no regrouping, resampling or added sources.",
        "splits": {split: {"rows": len(rows), "labels": dict(Counter(str(r["label"]) for r in rows))}
                   for split, rows in splits.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="original-split-", dir=output.parent) as directory:
        staged = Path(directory) / "data"
        staged.mkdir()
        for split, rows in splits.items():
            with (staged / f"ar12.{split}.jsonl").open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        report["output_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(staged.iterdir())
        }
        (staged / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".uvcache/prompt-injections-v2"))
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--from-import", type=Path,
                        help="Export original train/test from a previous import, without downloading")
    args = parser.parse_args()
    try:
        report = (export_original_splits(args.from_import, args.output_dir) if args.from_import
                  else import_dataset(args.output_dir, args.cache_dir, args.revision))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
