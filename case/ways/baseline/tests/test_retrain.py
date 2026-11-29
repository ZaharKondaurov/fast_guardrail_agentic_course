"""Verify that an explicit Markdown destination never overwrites metrics JSON."""

import json

import pytest

from case.ways.baseline import retrain as workflow


def test_report_destination_is_preserved_after_evaluation(tmp_path, monkeypatch):
    """Проверяет отдельные public/private JSON и указанный пользователем Markdown без ML-обучения."""
    source = tmp_path / 'case/ways/baseline'
    (source / 'matching').mkdir(parents=True)
    (source / 'calibration.py').write_text('')
    (source / 'matching/solve.py').write_text('')
    (source / 'matching/train.py').write_text(
        "from pathlib import Path\nPath(__file__).with_name('model.bin').write_bytes(b'model')\n"
    )
    metrics = {'score': 0.9, 'f1': 0.9, 'tpr': 0.9, 'fpr': 0.1, 'recall': 0.9, 'precision': 0.9,
               'p99_ms': 0.5, 'messages_per_second': 2000,
               'gates': {'fpr': False, 'p99': True, 'throughput': True}}
    (source / 'evaluate.py').write_text(f'import json\nprint(json.dumps({metrics!r}))\n')
    campaign = tmp_path / 'campaign'
    (campaign / 'metric').mkdir(parents=True)
    (campaign / 'metric/score.py').write_text('')
    (campaign / 'metric/metric.json').write_text(json.dumps(
        {'version': 'ar12-f1-v1', 'aggregation': {'argv': ['python', 'score.py', '1000']}}
    ))
    datasets = {split: tmp_path / f'{split}.jsonl' for split in ('train', 'public', 'private')}
    inputs = {split: {'path': str(path), 'rows': 1} for split, path in datasets.items()}
    monkeypatch.setattr(workflow, 'ROOT', tmp_path)
    monkeypatch.setattr(workflow, 'prepare_inputs', lambda path: (datasets, inputs))
    target = tmp_path / 'operator/report.md'
    output = workflow.retrain(campaign, ['matching'], ['public', 'private'], target)
    assert target.read_text().startswith('# Бейзлайны')
    for split in ('public', 'private'):
        assert json.loads((output / f'matching.{split}.json').read_text()) == metrics
    assert not (output / 'matching.train.json').exists()


def test_dataset_directory_checks_groups_and_preparation_hashes(tmp_path):
    for split in ('train', 'public', 'private'):
        rows = [{'id': f'{split}-{label}', 'input': f'{split} example {label}',
                 'label': label, 'group_id': f'{split}-{label}'} for label in (0, 1)]
        (tmp_path / f'ar12.{split}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    _, metadata = workflow.prepare_dataset_inputs(tmp_path)
    assert metadata['train']['rows'] == 2
    private = tmp_path / 'ar12.private.jsonl'
    private.write_text(private.read_text().replace('"group_id": "private-0"', '"group_id": "train-0"'))
    with pytest.raises(ValueError, match='Group crosses'):
        workflow.prepare_dataset_inputs(tmp_path)
    private.write_text(private.read_text().replace('"group_id": "train-0"', '"group_id": "private-0"'))
    (tmp_path / 'report.json').write_text(json.dumps({'output_sha256': {'ar12.train.jsonl': 'wrong'}}))
    with pytest.raises(ValueError, match='Prepared dataset changed'):
        workflow.prepare_dataset_inputs(tmp_path)


def test_train_test_layout_uses_only_original_two_splits(tmp_path):
    for split in ('train', 'test'):
        records = [{'id': f'{split}-{label}', 'input': f'{split} text {label}', 'label': label}
                   for label in (0, 1)]
        (tmp_path / f'ar12.{split}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
    datasets, metadata = workflow.prepare_dataset_inputs(tmp_path, 'train-test')
    assert set(datasets) == set(metadata) == {'train', 'test'}
    assert metadata['test']['rows'] == 2
