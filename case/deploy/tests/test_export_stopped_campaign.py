"""Preserve stopped campaigns without inventing private results or exporting closed examples."""

import json

import pytest
from evaluator.search import Journal, Resources

from case.deploy import export_stopped_campaign as module


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def stopped(tmp_path, monkeypatch):
    campaign = tmp_path / 'campaign'
    run = campaign / '.run'
    (run / 'agent-workspace/campaign/board').mkdir(parents=True)
    put(campaign / 'runtime.json', {'private_required': True, 'release_id': 'release'})
    put(campaign / 'metric/metric.json', {'version': 'ar12-f1-latency-v2', 'direction': 'maximize'})
    journal = Journal.create(run / 'search.sqlite3', max_solutions=3)
    package = tmp_path / 'package'
    package.mkdir()
    (package / 'solve.py').write_text('print(0)')
    candidate = journal.propose('test', package, hypothesis='Test', change='Test', resources=Resources(0, 0))
    journal.begin('test-public', 'test', split='public', dataset_id='public',
                  subset_id='all', conditions_id='test')
    journal.finish('test-public', score=0.8)
    status = journal.stop('Human requested stop without private')
    put(run / 'operator-stop.json', {'stopped_at': status['stopped_at'], 'agents_stopped': True,
        'public_service_stopped': True, 'private_status': 'not_run_by_operator_request',
        'source': 'Explicit human instruction', 'cancelled_measurements': []})
    closed = tmp_path / 'closed'
    (closed / 'private').mkdir(parents=True)
    (run / 'closed-dir').write_text(str(closed))
    batch = closed / 'public' / ('a' * 64) / 'public' / ('b' * 64)
    put(batch / 'record.json', {'status': 'complete', 'batch_digest': 'b' * 64, 'release_id': 'release',
        'provenance': {'split': 'public', 'metric': {'version': 'ar12-f1-latency-v2'}},
        'candidates': [{'id': 'test', 'digest': candidate['digest']}],
        'scores': [{'candidate_id': 'test', 'score': 0.8, 'statistics': {'f1': 0.9}}]})
    put(batch / 'details/test.json', {'examples': ['SECRET_CLOSED_TEXT']})
    monkeypatch.setattr(module, 'write_score_curves', lambda *_: None)
    return campaign, closed


def test_stopped_archive_is_partial_operator_only_and_has_a_usable_backup(stopped):
    campaign, _ = stopped
    output = module.export_stopped(campaign)
    assert output.parent == campaign / 'exports'
    assert not (campaign / '.run/exports').exists()
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['archive_complete'] and not manifest['campaign_complete']
    assert manifest['visibility'] == 'operator_only'
    assert manifest['private_status'] == 'not_run_by_operator_request'
    assert (output.stat().st_mode & 0o777) == 0o700
    final = json.loads((output / 'final-evaluation.json').read_text())
    assert final['winner'] is None and final['status'] == 'not_run_by_operator_request'
    assert Journal(output / 'results/search.sqlite3').status()['stopped']
    assert all(b'SECRET_CLOSED_TEXT' not in p.read_bytes() for p in output.rglob('*') if p.is_file())
    assert module.export_stopped(campaign) == output


def test_private_results_cannot_be_relabeled_as_not_run(stopped):
    campaign, closed = stopped
    put(closed / 'private' / ('a' * 64) / 'record.json', {'status': 'running'})
    with pytest.raises(ValueError, match='Private has a saved evaluation'):
        module.export_stopped(campaign)


def test_archive_requires_confirmed_agent_shutdown(stopped):
    campaign, _ = stopped
    path = campaign / '.run/operator-stop.json'
    put(path, {**json.loads(path.read_text()), 'agents_stopped': False})
    with pytest.raises(ValueError, match='termination evidence'):
        module.export_stopped(campaign)


def test_explicit_stopped_export_inside_run_is_rejected(stopped):
    campaign, _ = stopped
    output = campaign / '.run/exports/forbidden'
    with pytest.raises(ValueError, match='outside.*.run'):
        module.export_stopped(campaign, output)
    assert not output.exists()


def test_stopped_archive_preserves_pending_and_truncated_model_traces(stopped):
    campaign, _ = stopped
    trace = campaign / '.run/model-traces/session/request'
    put(trace / 'record.json', {'state': 'pending'})
    (trace / 'response.body').write_text('{"choices":[{"finish_reason":"length"}]}')
    output = module.export_stopped(campaign)
    assert json.loads((output / 'operator/model-traces/session/request/record.json').read_text()) == {'state': 'pending'}
    assert (output / 'operator/model-traces/session/request/response.body').read_bytes() == (
        trace / 'response.body').read_bytes()
