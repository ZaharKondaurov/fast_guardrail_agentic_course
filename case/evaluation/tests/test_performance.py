"""One trusted train profile reused across subsets and both closed splits."""

import base64
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
from evaluator.metric_package import freeze_metric
from evaluator.reliability import empty_usage
from evaluator.runner import SolveResult
from fastapi.testclient import TestClient

from case.evaluation import service, train
from case.evaluation.performance import profile_path, validate


@pytest.fixture
def setup(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    draft = tmp_path / 'draft'
    draft.mkdir()
    for name in ('metric.json', 'score.py'):
        (draft / name).write_bytes((root / 'metric' / name).read_bytes())
    metric = tmp_path / 'metric'
    freeze_metric(draft, metric)
    datasets = {}
    for split, count in [('train', 4), ('public', 6), ('private', 8)]:
        path = datasets[split] = tmp_path / f'{split}.jsonl'
        path.write_text(''.join(json.dumps({'id': f'{split}-{i}',
            'input': f'{split} {"unsafe" if i % 2 else "safe"} {i}', 'reference': str(i % 2)}) + '\n'
            for i in range(count)))
    monkeypatch.setenv('AR12_PERFORMANCE_DIR', str(tmp_path / 'performance'))
    settings = service.Settings(dataset_path=datasets['train'], metric_path=metric,
        state_dir=tmp_path / 'train-state', token='test-token', runner_image='test-runner',
        uses_model=False, release_id='release', finalists=1, output_count=1, retry_delay=0)
    calls = {'benchmark': [], 'quality': []}

    def solve(candidate, text, *, parameters=None):
        if parameters:
            calls['benchmark'].append(json.loads(text))
            answer = json.dumps({'benchmark': 'ar12-persistent-train-v1', 'source_split': 'train',
                'warmup_iterations': 5, 'measurement_iterations': 100, 'seed': 42,
                'durations_ns': [6_000_000] * 100})
            return SolveResult(answer, empty_usage(), 2.0)
        calls['quality'].append(text)
        return SolveResult(str(int('unsafe' in text)), empty_usage(), 0.001)

    candidate = {'id': 'test', 'files': {'solve.py': base64.b64encode(b'print(0)').decode()}}
    return settings, datasets, calls, solve, candidate


def test_one_train_measurement_is_reused_by_public_private_and_other_train_subsets(setup):
    settings, datasets, calls, solve, candidate = setup
    headers = {'Authorization': 'Bearer test-token'}
    configured = train.TrainSettings(settings, campaign_id='campaign', case_id='ar12',
                                     dataset_id='train', conditions_id='fixed', tracking=False)
    with TestClient(train.create_app(configured, solve=solve), headers=headers) as client:
        submitted = client.post('/v1/evaluations', json={'candidate': candidate})
        assert submitted.status_code == 202, submitted.text
        result = client.get('/v1/evaluations/' + submitted.json()['evaluation_id']).json()
        assert result['status'] == 'FINISHED', result
        expected = result['aggregation']['score']
        assert expected == pytest.approx(math.exp(-3))  # F1=1, train p99=6ms, limit=3ms.
        assert result['aggregation']['statistics']['messages'] == 4
        assert result['aggregation']['statistics']['timing_samples'] == 100
        assert result['metrics']['solver_seconds'] == pytest.approx(2.004)
        client.post('/v1/evaluations', json={'candidate': candidate, 'example_ids': ['train-0', 'train-1']})
    assert len(calls['benchmark']) == 1 and len(calls['benchmark'][0]) == 100
    assert all(text.startswith('train ') for text in calls['benchmark'][0])
    for split in ('public', 'private'):
        configured = replace(settings, dataset_path=datasets[split],
                             state_dir=settings.state_dir.parent / f'{split}-state', split=split)
        with TestClient(service.create_app(configured, solve=solve), headers=headers) as client:
            submitted = client.post('/v1/evaluations', json={'candidates': [candidate]})
            assert submitted.status_code == 202, submitted.text
            if split == 'public':
                result = client.get('/v1/evaluations/' + submitted.json()['evaluation_id']).json()
                assert result['scores'] == [{'candidate_id': 'test', 'score': expected}]
            else:
                assert client.get('/v1/evaluations').json() == {'status': 'complete'}
        record = next(configured.state_dir.rglob('record.json'))
        statistics = json.loads(record.read_text())['scores'][0]['statistics']
        assert statistics['messages'] == (6 if split == 'public' else 8)
        assert statistics['durations_ns'] == [6_000_000] * 100
    assert len(calls['benchmark']) == 1
    assert len(calls['quality']) == 4 + 6 + 8


@pytest.mark.parametrize('split', ['public', 'private'])
def test_missing_train_profile_is_rejected_before_an_evaluation_is_reserved(setup, split):
    settings, datasets, calls, solve, candidate = setup
    configured = replace(settings, dataset_path=datasets[split],
                         state_dir=settings.state_dir.parent / f'{split}-state', split=split)
    with TestClient(service.create_app(configured, solve=solve),
                    headers={'Authorization': 'Bearer test-token'}) as client:
        result = client.post('/v1/evaluations', json={'candidates': [candidate]})
        assert result.status_code == 422
    assert not list(configured.state_dir.rglob('record.json'))
    assert not calls['benchmark'] and not calls['quality']


def test_profile_identity_changes_with_model_image_and_campaign(setup):
    settings, _, _, _, _ = setup
    path, identity = profile_path(settings, 'a' * 64)
    assert profile_path(settings, 'b' * 64)[0] != path
    assert profile_path(replace(settings, runner_image='different'), 'a' * 64)[0] != path
    assert profile_path(replace(settings, release_id='other-campaign'), 'a' * 64)[0] != path
    forged = {**identity, 'candidate_digest': 'b' * 64, 'source_split': 'train',
              'warmup_iterations': 5, 'measurement_iterations': 100, 'seed': 42,
              'durations_ns': [100_000] * 100}
    with pytest.raises(ValueError, match='Invalid trusted'):
        validate(forged, identity)
