"""Keep operator diagnostics in the project while using an unmodified Arena checkout."""

import base64
import json
from contextlib import contextmanager
from dataclasses import replace

import pytest
from evaluator import service as original_service
from evaluator import train as original_train
from evaluator.contracts import Criterion, Metric
from evaluator.metric_package import freeze_metric
from evaluator.metrics import CommandMetricError
from evaluator.reliability import empty_usage
from evaluator.runner import SolveResult
from evaluator.tracking import sanitize_record
from fastapi.testclient import TestClient

from case.deploy.export_campaign import evaluation_records
from case.deploy.upload_limits import MAX_BODY_BYTES
from case.evaluation import service, train
from case.evaluation.metrics import aggregate_report

STATISTICS = {'f1': 0.9, 'tpr': 0.8, 'fpr': 0.1, 'precision': 0.95,
              'p99_ms': 6, 'messages_per_second': 900, 'latency_penalty': 0.367,
              'durations_ns': [5_000_000, 6_000_000],
              'nested': {'optional': None, 'passed': False, 'operator_only': 'diagnostic'}}


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(original_service, 'export_configured', lambda *_: [])
    draft = tmp_path / 'draft'
    draft.mkdir()
    (draft / 'score.py').write_text('print(\'{"score": 1}\')\n')
    count = tmp_path / 'aggregation-calls.txt'
    (draft / 'aggregate.py').write_text(
        'import json\nfrom pathlib import Path\n'
        f'with Path({str(count)!r}).open("a") as stream: stream.write("call\\n")\n'
        f'print(json.dumps({{"score": 0.3, "statistics": {STATISTICS!r}}}))\n'
    )
    (draft / 'metric.json').write_text(json.dumps({
        'version': 'statistics-v1', 'kind': 'command',
        'command': {'argv': ['python', 'score.py']},
        'aggregation': {'argv': ['python', 'aggregate.py']},
    }))
    metric = tmp_path / 'metric'
    freeze_metric(draft, metric)
    dataset = tmp_path / 'input.jsonl'
    dataset.write_text('{"id":"one","input":"synthetic input","reference":"1"}\n')
    return service.Settings(dataset_path=dataset, metric_path=metric, state_dir=tmp_path / 'state',
                            token='test-token', runner_image='unused-test-runner', uses_model=False,
                            release_id='test-release', case_id='ar12',
                            finalists=1, output_count=1, retry_delay=0)


def solve(*_):
    return SolveResult('1', empty_usage(), 0.001)


def candidate():
    return {'id': 'candidate', 'files': {'solve.py': base64.b64encode(b'print(1)').decode()}}


@pytest.mark.parametrize('split', ['train', 'public', 'private'])
def test_project_transport_limit_accepts_a_content_length_above_upstream_default(settings, split):
    configured = replace(settings, split='private' if split == 'train' else split)
    app = (train.create_app(train.TrainSettings(configured, campaign_id='test', case_id='ar12',
                dataset_id='train', conditions_id='fixed', tracking=False), solve=solve)
           if split == 'train' else service.create_app(configured, solve=solve))
    payload = {'candidate': candidate()} if split == 'train' else {'candidates': [candidate()]}
    # Exercise the Content-Length admission check without allocating a giant model.
    with TestClient(app, headers={'Authorization': 'Bearer test-token'}) as client:
        result = client.post('/v1/evaluations', json=payload,
                             headers={'Content-Length': str(70 * 1024 * 1024 + 1)})
        assert result.status_code == 202, result.text
    assert configured.max_body_bytes is None
    assert MAX_BODY_BYTES == 128 * 1024 * 1024


@pytest.mark.parametrize('split', ['train', 'public', 'private'])
def test_explicit_lower_transport_limit_is_preserved(settings, split):
    configured = replace(settings, split='private' if split == 'train' else split, max_body_bytes=64)
    app = (train.create_app(train.TrainSettings(configured, campaign_id='test', case_id='ar12',
                dataset_id='train', conditions_id='fixed', tracking=False), solve=solve)
           if split == 'train' else service.create_app(configured, solve=solve))
    payload = {'candidate': candidate()} if split == 'train' else {'candidates': [candidate()]}
    with TestClient(app, headers={'Authorization': 'Bearer test-token'}) as client:
        assert client.post('/v1/evaluations', json=payload).status_code == 413


@contextmanager
def api(app, headers):
    client = TestClient(app, headers=headers)
    try:
        yield client
    finally:
        client.close()


def test_report_preserves_statistics_without_changing_the_scalar_core_api(settings):
    from evaluator.metric_package import load_metric
    from evaluator.metrics import aggregate_results

    metric = load_metric(settings.metric_path)
    assert aggregate_report(metric, [{'score': 1}]) == {'score': 0.3, 'statistics': STATISTICS}
    assert aggregate_results(metric, [{'score': 1}]) == 0.3
    simple = Metric(version='v1', instruction='Judge', criteria=[
        Criterion(id='correct', question='Correct?', weight=1),
    ])
    assert aggregate_report(simple, [{'score': 2}, {'score': 4}]) == {'score': 3}
    with pytest.raises(ValueError, match='empty'):
        aggregate_report(simple, [])


@pytest.mark.parametrize('split', ['public', 'private'])
def test_closed_diagnostics_survive_restart_without_api_or_tracking_exposure(settings, split):
    configured = replace(settings, split=split, tracking_dir=settings.state_dir.parent / 'tracking')
    bundle = {'candidates': [candidate()]}
    headers = {'Authorization': 'Bearer test-token'}
    with api(service.create_app(configured, solve=solve), headers) as client:
        response = client.post('/v1/evaluations', json=bundle)
        assert response.status_code == 202, response.text
        identifier = response.json().get('evaluation_id')
        endpoint = '/v1/evaluations' + (f'/{identifier}' if split == 'public' else '')
        expected: dict[str, object] = {'status': 'complete'}
        if split == 'public':
            expected.update(evaluation_id=identifier, scores=[{'candidate_id': 'candidate', 'score': 0.3}])
        assert client.get(endpoint).json() == expected
    record = next(path for path in configured.state_dir.rglob('record.json')
                  if 'scores' in json.loads(path.read_text()))
    saved = json.loads(record.read_text())
    assert saved['scores'][0]['statistics'] == STATISTICS
    assert list(evaluation_records(configured.state_dir)) == [saved]
    details = json.loads((record.parent / 'details/candidate.json').read_text())
    assert details['aggregation']['statistics'] == STATISTICS
    exported = json.loads(next(path for path in configured.tracking_dir.rglob('candidate.json')).read_text())
    assert 'statistics' not in exported['metrics']
    assert exported['aggregation']['statistics'] == STATISTICS
    if split == 'public':
        shared = sanitize_record(exported)
        assert 'aggregation' not in shared
        assert shared['metrics'] == {'score': 0.3}
    operator = sanitize_record(exported, operator=True)
    assert operator['aggregation']['statistics'] == STATISTICS
    with api(service.create_app(configured, solve=solve), headers) as client:
        assert client.get(endpoint).json() == expected
        assert client.post('/v1/evaluations', json=bundle).json() == expected
    assert (configured.state_dir.parent / 'aggregation-calls.txt').read_text() == 'call\n'


def test_train_saves_the_same_diagnostics_and_reuses_evaluation(settings):
    configured = train.TrainSettings(settings, campaign_id='campaign', case_id='ar12',
                                     dataset_id='train', conditions_id='fixed', tracking=False)
    headers = {'Authorization': 'Bearer test-token'}
    submission = {'candidate': candidate(), 'example_ids': ['one']}
    with api(train.create_app(configured, solve=solve), headers) as client:
        response = client.post('/v1/evaluations', json=submission)
        assert response.status_code == 202, response.text
        identifier = response.json()['evaluation_id']
        result = client.get(f'/v1/evaluations/{identifier}').json()
        assert result['status'] == 'FINISHED', result
        assert result['aggregation']['statistics'] == STATISTICS
        assert result['metrics']['score'] == 0.3
    record = next(settings.state_dir.glob('evaluations/*/record.json'))
    assert json.loads(record.read_text())['aggregation']['statistics'] == STATISTICS
    with api(train.create_app(configured, solve=solve), headers) as client:
        assert client.get(f'/v1/evaluations/{identifier}').json()['aggregation']['statistics'] == STATISTICS
        assert client.post('/v1/evaluations', json=submission).json()['evaluation_id'] == identifier
    assert (settings.state_dir.parent / 'aggregation-calls.txt').read_text() == 'call\n'


def test_factories_do_not_patch_original_arena_modules(settings):
    original_closed = original_service.create_app
    original_open = original_train.create_app
    scalar = original_service.aggregate_results
    service.create_app(settings, solve=solve)
    configured = train.TrainSettings(replace(settings, state_dir=settings.state_dir.parent / 'train'),
                                     campaign_id='c', case_id='c', dataset_id='d', conditions_id='fixed',
                                     tracking=False)
    train.create_app(configured, solve=solve)
    assert original_service.create_app is original_closed
    assert original_train.create_app is original_open
    assert original_service.aggregate_results is scalar
    assert not hasattr(original_service, 'aggregate_report')
    assert not hasattr(original_train, 'aggregate_report')


@pytest.mark.parametrize('split', ['train', 'private'])
def test_failed_aggregation_keeps_measured_judge_resources(settings, split, monkeypatch):
    module = train if split == 'train' else service

    def fail(metric, results, *, usage, **_):
        usage.update(prompt_tokens=5, completion_tokens=2, total_tokens=7,
                     attempts=1, unreported_attempts=1)
        raise CommandMetricError('incomplete aggregation', {'model_usage_complete': False})

    monkeypatch.setattr(module, 'aggregate_report', fail)
    if split == 'train':
        configured = train.TrainSettings(settings, campaign_id='c', case_id='c', dataset_id='d',
                                         conditions_id='fixed', tracking=False)
        app = train.create_app(configured, solve=solve)
    else:
        app = service.create_app(settings, solve=solve)
    with api(app, {'Authorization': 'Bearer test-token'}) as client:
        payload = {'candidate': candidate()} if split == 'train' else {'candidates': [candidate()]}
        response = client.post('/v1/evaluations', json=payload)
        assert response.status_code == 202, response.text
    if split == 'train':
        record = json.loads(next(settings.state_dir.glob('evaluations/*/record.json')).read_text())
        aggregation = record['aggregation']
        assert record['status'] == 'FAILED'
        assert record['metrics']['judge_tokens'] == 7
        assert record['metrics']['judge_unreported_attempts'] == 1
    else:
        record_path = next(settings.state_dir.glob('*/record.json'))
        assert json.loads(record_path.read_text())['status'] == 'failed'
        details = json.loads((record_path.parent / 'details/candidate.json').read_text())
        aggregation = details['aggregation']
    assert aggregation['status'] == 'failed'
    assert aggregation['resources']['judge']['usage']['total_tokens'] == 7
    assert 'statistics' not in aggregation
