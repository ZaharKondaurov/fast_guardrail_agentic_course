"""Validate upstream label semantics and stable IDs independently of network access."""

import csv
import hashlib
import json

import pytest

from case.dataset.import_prompt_injections_v2 import DATASET, convert_rows, export_original_splits, import_dataset


def source_row(**changes):
    return {"text": "Ordinary text", "label": "0", "technique": "ordinary",
            "language": "en", "source": "v2", **changes}


def test_preserves_labels_and_provenance():
    rows = convert_rows([source_row(), source_row(text="Injected text", label="1", technique="obfuscation")], "train")
    assert [row["label"] for row in rows] == [0, 1]
    assert rows[1]["class"] == "obfuscation"
    assert rows[1]["source_dataset"] == DATASET
    assert rows[1]["source_version"] == "v2"
    assert rows[1]["language"] == "en"
    assert rows[0]["id"] != convert_rows([source_row()], "test")[0]["id"]


@pytest.mark.parametrize("changes", [{"label": "benign"}, {"text": " "}, {"technique": None}])
def test_rejects_invalid_upstream_fields(changes):
    with pytest.raises(ValueError):
        convert_rows([source_row(**changes)], "train")


def test_import_never_overwrites_or_accepts_floating_revisions(tmp_path):
    with pytest.raises(FileExistsError):
        import_dataset(tmp_path, tmp_path / "cache", "a" * 40)
    with pytest.raises(ValueError, match="commit SHA"):
        import_dataset(tmp_path / "new", tmp_path / "cache", "main")


def test_original_export_preserves_upstream_membership_and_checks_hashes(tmp_path):
    source = tmp_path / 'import'
    raw = source / 'upstream/data'
    raw.mkdir(parents=True)
    hashes = {}
    for split in ('train', 'test'):
        path = raw / f'{split}.csv'
        records = [source_row(text=f'{split} safe'), source_row(text=f'{split} injected', label='1')]
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        hashes[f'data/{split}.csv'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (source / 'report.json').write_text(json.dumps({'dataset': DATASET, 'revision': 'a' * 40,
        'source_splits': {'train': 2, 'test': 2}, 'source_sha256': hashes}))
    output = tmp_path / 'export'
    export_original_splits(source, output)
    for split in ('train', 'test'):
        rows = [json.loads(line) for line in (output / f'ar12.{split}.jsonl').read_text().splitlines()]
        assert [row['input'] for row in rows] == [f'{split} safe', f'{split} injected']
        assert all(row['source_split'] == split and 'group_id' not in row for row in rows)
    (raw / 'test.csv').write_text('changed')
    with pytest.raises(ValueError, match='CSV changed'):
        export_original_splits(source, tmp_path / 'invalid')
    assert not (tmp_path / 'invalid').exists()
