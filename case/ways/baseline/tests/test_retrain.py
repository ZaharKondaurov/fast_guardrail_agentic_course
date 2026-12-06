"""Verify that an explicit Markdown destination never overwrites metrics JSON."""

import json
import sys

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
    for split, path in datasets.items():
        path.write_text(''.join(json.dumps({'id': f'{split}-{i}', 'input': f'{split} {i}', 'label': i % 2}) + '\n'
                                for i in range(10)))
    inputs = {split: {'path': str(path), 'rows': 1} for split, path in datasets.items()}
    monkeypatch.setattr(workflow, 'ROOT', tmp_path)
    monkeypatch.setattr(workflow, 'prepare_inputs', lambda path: (datasets, inputs))
    target = tmp_path / 'operator/report.md'
    output = workflow.retrain(campaign, ['matching'], ['public', 'private'], target)
    assert target.read_text().startswith('# Бейзлайны')
    for split in ('public', 'private'):
        assert json.loads((output / f'matching.{split}.json').read_text()) == metrics
    assert not (output / 'matching.train.json').exists()


def test_dataset_directory_checks_groups_and_preparation_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, 'CURRENT_DATASET_DIR', tmp_path)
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


def test_train_test_layout_uses_only_original_two_splits(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, 'CURRENT_ORIGINAL_DATASET_DIR', tmp_path)
    for split in ('train', 'test'):
        records = [{'id': f'{split}-{label}', 'input': f'{split} text {label}', 'label': label}
                   for label in (0, 1)]
        (tmp_path / f'ar12.{split}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
    datasets, metadata = workflow.prepare_dataset_inputs(tmp_path, 'train-test')
    assert set(datasets) == set(metadata) == {'train', 'test'}
    assert metadata['test']['rows'] == 2


def test_cli_defaults_to_current_mixture(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, 'ROOT', tmp_path)
    captured = {}

    def retrain(campaign, names, splits, report, **kwargs):
        captured.update(campaign=campaign, names=names, splits=splits, **kwargs)
        return tmp_path / 'output'

    monkeypatch.setattr(workflow, 'retrain', retrain)
    monkeypatch.setattr(sys, 'argv', ['retrain', '--candidate', 'boosting'])
    workflow.main()
    assert captured['campaign'] is None
    assert captured['dataset_dir'] == tmp_path / workflow.CURRENT_DATASET_DIR
    assert captured['names'] == ['boosting']
    assert captured['splits'] == ['public', 'private']


@pytest.mark.parametrize(('version', 'limit'), [('ar12-f1-latency-v4', 5), ('ar12-f1-latency-v5', 3)])
def test_report_uses_latency_limit_of_selected_metric(tmp_path, version, limit):
    (tmp_path / 'boosting.public.json').write_text(json.dumps({
        'score': 0.9, 'f1': 0.9, 'tpr': 0.9, 'fpr': 0.1, 'recall': 0.9, 'precision': 0.9,
        'p99_ms': 2.0, 'messages_per_second': 2000,
        'gates': {'fpr': False, 'p99': True, 'throughput': True},
    }))
    manifest = {
        'metric_version': version, 'dataset_name': 'current', 'inputs': {},
        'calibration': 'train only', 'benchmark': '5+100',
        'started_at': 'start', 'finished_at': 'end', 'elapsed_seconds': 1.0, 'command': ['retrain'],
        'candidates': {'boosting': {'evaluations': {'public': {'report': 'boosting.public.json'}}}},
    }
    report = tmp_path / 'report.md'
    workflow.write_report(tmp_path, manifest, report)
    assert f'exp(-max(p99_ms − {limit}, 0))' in report.read_text()
    assert f'p99 ≤ {limit} мс' in report.read_text()


def test_missing_current_data_does_not_fall_back_to_old_files(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, 'ROOT', tmp_path)
    old = tmp_path / 'case/dataset/ar12-deduplicated-v2'
    old.mkdir(parents=True)
    (old / 'ar12.train.jsonl').write_text('old data')
    monkeypatch.setattr(sys, 'argv', ['retrain', '--candidate', 'boosting'])
    with pytest.raises(FileNotFoundError, match='ar12-grouped-v2-yanismiraoui-sourced'):
        workflow.main()
    assert not (tmp_path / 'case/ways/baseline/.results').exists()


@pytest.mark.parametrize('old', ['case/dataset/ar12-deduplicated-v2', '.run/ar12-grouped-v1',
                                '.run/ar12-grouped-v2-yanismiraoui'])
def test_old_dataset_is_rejected_before_any_file_reads(tmp_path, monkeypatch, old):
    monkeypatch.setattr(workflow, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='Obsolete or unsupported dataset'):
        workflow.retrain(None, ['boosting'], ['public', 'private'], dataset_dir=tmp_path / old)
    assert not (tmp_path / 'case/ways/baseline/.results').exists()


def test_old_campaign_is_rejected_before_training_or_frozen_file_access(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, 'ROOT', tmp_path)
    campaign = tmp_path / 'old-campaign'
    campaign.mkdir()
    (campaign / 'runtime.json').write_text(json.dumps({
        'closed_source_dir': 'case/dataset/ar12-deduplicated-v2',
    }))
    with pytest.raises(ValueError, match='Obsolete or unsupported dataset'):
        workflow.retrain(campaign, ['boosting'], ['public', 'private'])
    assert not (tmp_path / 'case/ways/baseline/.results').exists()


def test_campaign_cannot_mix_current_closed_splits_with_stale_train(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, 'ROOT', tmp_path)
    data = tmp_path / workflow.CURRENT_DATASET_DIR
    data.mkdir(parents=True)
    rows = [{'id': f'train-{i}', 'input': f'current {i}', 'label': i % 2} for i in range(6)]
    (data / 'ar12.train.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    for split in ['public', 'private']:
        (data / f'ar12.{split}.jsonl').write_text('')
    campaign = tmp_path / 'campaign'
    fitting = campaign / 'data'
    fitting.mkdir(parents=True)
    (fitting / 'train.jsonl').write_text(json.dumps({'id': 'old', 'input': 'stale', 'label': 0}) + '\n')
    (campaign / 'evaluation-ids.txt').write_text('train-0\ntrain-1\n')
    (campaign / 'runtime.json').write_text(json.dumps({
        'closed_source_dir': str(data), 'source_train': str(data / 'ar12.train.jsonl'),
        'data_dir': str(fitting), 'evaluation_ids': str(campaign / 'evaluation-ids.txt'),
    }))
    (campaign / 'dataset.lock.json').write_text('{}')
    with pytest.raises(ValueError, match='Campaign train must be the current'):
        workflow.prepare_inputs(campaign)
