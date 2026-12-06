"""Check the closed-data and campaign boundaries without models or Docker."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from evaluator.search import Journal

from case.deploy.agent_access import MAX_BODY, GatewayRequest, OperatorAccess, Route
from case.deploy.agent_journal import isolate_journal, validate_journal_directory
from case.deploy.agents import docker_command, validate_workspace


@pytest.fixture
def agent_inputs(tmp_path):
    source = tmp_path / 'campaign'
    run = source / '.run'
    run.mkdir(parents=True)
    journal = Journal.create(run / 'search.sqlite3', max_solutions=3)
    isolate_journal(run)
    workspace = run / 'agent-workspace'
    for name in ('arena/common', 'arena/prompts', 'arena/evaluator', 'case/agents',
                 'case/metric', 'case/ways/baseline', 'campaign/metric', 'data', 'baselines'):
        (workspace / name).mkdir(parents=True)
    config = {'release_id': 'current', 'dataset_id': 'current-train',
              'conditions_id': 'current', 'research_model': 'fixed-model'}
    (workspace / 'campaign/runtime.json').write_text(json.dumps(config))
    (workspace / 'campaign/campaign.md').write_text('Current campaign')
    (workspace / 'campaign/preparation.md').write_text('Prepared')
    (workspace / 'data/train.jsonl').write_text('{"input":"allowed train"}\n')
    (workspace / '.agent-origin.json').write_text(json.dumps({
        'campaign': str(source), 'runtime': config,
    }))
    secret = tmp_path / 'operator-secrets'
    secret.mkdir()
    credentials = secret / 'model-access.json'
    credentials.write_text(json.dumps({'model': 'fixed-model',
        'model_base_url': 'https://model.current.invalid/v1', 'api_key': 'UPSTREAM_SECRET'}))
    for name in ('train', 'public', 'private'):
        (secret / f'{name}-token').write_text(f'UPSTREAM_{name}_SECRET')
    private = secret / 'private-access.json'
    private.write_text(json.dumps({'url': 'http://private.current.invalid',
                                  'finalists': 1, 'output_count': 1}))
    args = SimpleNamespace(
        workspace=workspace, credentials=credentials, journal_dir=run / 'agent-journal',
        config=private, private_config=True, network='none', name='test', role='orchestrator',
        memory='8g', cpus='4', image='agent-image', assignment=None, round_size=3,
        train_url='http://train.current.invalid', public_url='http://public.current.invalid',
        train_token=secret / 'train-token', public_token=secret / 'public-token',
        private_token=secret / 'private-token',
    )
    return args, journal


@pytest.mark.parametrize('role', ['orchestrator', 'researcher'])
def test_agent_has_no_operator_run_mount_real_credentials_or_external_network(agent_inputs, role):
    args, _ = agent_inputs
    args.role = role
    with OperatorAccess(args, start=False) as access:
        command = docker_command(args, access)
        assert command[command.index('--network') + 1] == 'none'
        sources = [command[index + 1] for index, item in enumerate(command) if item == '--mount']
        assert any(f'src={args.journal_dir},dst=/search' in item for item in sources)
        assert not any(f'src={args.journal_dir.parent},' in item for item in sources)
        assert not any(str(args.credentials) in item or str(args.private_token) in item for item in sources)
        assert not any('docker.sock' in item for item in sources)
        for path in access.directory.glob('*.json'):
            assert 'UPSTREAM_' not in path.read_text()
        assert 'case.agents.access_bridge' in command
        assert command[command.index('--public-url') + 1].startswith('http://127.0.0.1:')
        assert 'PYTHONHASHSEED=42' in command
        assert 'PYTHONDONTWRITEBYTECODE=1' in command
        assert 'AR12_SEED=42' in command
        assert 'OMP_NUM_THREADS=1' in command
        assert f'ARENA_MAX_BUNDLE_BYTES={MAX_BODY}' in command


def test_operator_gateway_pins_model_sampling():
    route = Route('model', 'https://fixed.invalid/v1', 'secret', {'research_model': 'fixed', 'seed': 123})
    captured = []

    def transport(method, url, headers, body, timeout):
        captured.append(json.loads(body))
        return 200, b'{}'

    route.forward('POST', '/v1/chat/completions', json.dumps({
        'model': 'fixed', 'messages': [], 'seed': 999, 'temperature': 1, 'top_p': 0.1,
    }).encode(), transport)
    assert (captured[0]['seed'], captured[0]['temperature'], captured[0]['top_p']) == (123, 0, 1)


def test_proxy_reports_oversized_upload_as_413_without_reading_or_forwarding_it():
    handler = object.__new__(GatewayRequest)
    handler.headers = {'Content-Length': str(MAX_BODY + 1)}
    handler.send_error = Mock()
    handler.rfile = Mock()
    handler.handle_request()
    handler.send_error.assert_called_once_with(413, 'Request body too large')
    handler.rfile.read.assert_not_called()


def test_operator_run_with_private_artifacts_cannot_be_mounted(agent_inputs):
    args, _ = agent_inputs
    args.journal_dir = args.journal_dir.parent
    with pytest.raises(ValueError):
        validate_journal_directory(args.journal_dir)


@pytest.mark.parametrize('extra', ['case/campaign/other/report.md', 'data/public.jsonl',
                                  'data/ar12.private.jsonl', 'other-campaign/report.md'])
def test_foreign_campaigns_and_closed_splits_cannot_enter_the_workspace(agent_inputs, extra):
    args, _ = agent_inputs
    path = args.workspace / extra
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('forbidden synthetic data')
    with pytest.raises(ValueError):
        validate_workspace(args.workspace)


def test_model_gateway_rejects_foreign_urls_and_model_overrides():
    route = Route('model', 'https://fixed.invalid/v1', 'secret', {'research_model': 'fixed'})
    fetch = Mock()
    for method, path, body in [
        ('GET', 'https://other-campaign.invalid/data', b''),
        ('POST', '/v1/chat/completions', b'{"model":"other","messages":[]}'),
        ('POST', '/v1/chat/completions', b'{"model":"fixed","messages":[],"models":["other"]}'),
        ('POST', '/v1/chat/completions', json.dumps({'model': 'fixed', 'messages': [
            {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'https://foreign/data'}}]},
        ]}).encode()),
    ]:
        with pytest.raises(ValueError):
            route.forward(method, path, body, fetch)
    fetch.assert_not_called()


@pytest.mark.parametrize('kind', ['train', 'public', 'private'])
def test_gateway_cannot_request_other_campaigns_or_raw_files(kind):
    route = Route(kind, 'http://current.invalid', 'secret', {})
    fetch = Mock()
    for path in ('/data/private.jsonl', '/operator/record.json', '/v1/evaluations/../other',
                 'http://other.invalid/v1/evaluations', '/v1/evaluations?campaign=other'):
        with pytest.raises(ValueError):
            route.forward('GET', path, b'', fetch)
    fetch.assert_not_called()


def test_gateway_refuses_foreign_train_records_and_extra_closed_metrics():
    config = {'dataset_id': 'mine', 'conditions_id': 'mine'}
    for kind, payload in [
        ('train', {'split': 'train', 'params': {'dataset_id': 'other', 'conditions_id': 'mine'},
                   'examples': ['foreign secret']}),
        ('public', {'status': 'complete', 'evaluation_id': 'id', 'scores': [], 'examples': ['secret']}),
        ('private', {'status': 'complete', 'score': 1}),
    ]:
        route = Route(kind, 'http://current.invalid', 'secret', config)
        with pytest.raises(ValueError):
            route.forward('GET', '/v1/evaluations', b'', lambda *args, value=payload: (200, json.dumps(value).encode()))


def test_journal_migration_preserves_history_and_legacy_path(tmp_path):
    journal = Journal.create(tmp_path / 'search.sqlite3', max_solutions=7)
    before = journal.export()
    directory = isolate_journal(tmp_path)
    assert journal.export() == before
    assert (tmp_path / 'search.sqlite3').is_symlink()
    assert directory == isolate_journal(tmp_path)
    validate_journal_directory(directory)


def test_gateway_injects_only_the_operator_credential_for_a_fixed_upstream():
    route = Route('model', 'https://current.invalid/v1', 'operator-only-secret', {'research_model': 'fixed'})
    fetch = Mock(return_value=(200, b'{"choices":[]}'))
    route.forward('POST', '/v1/chat/completions', b'{"model":"fixed","messages":[]}', fetch)
    assert fetch.call_args.args[1] == 'https://current.invalid/v1/chat/completions'
    assert fetch.call_args.args[2]['Authorization'] == 'Bearer operator-only-secret'


def test_journal_migration_refuses_a_running_evaluation(tmp_path):
    from evaluator.search import Resources
    journal = Journal.create(tmp_path / 'search.sqlite3', max_solutions=2)
    candidate = tmp_path / 'candidate'
    candidate.mkdir()
    (candidate / 'solve.py').write_text('# example')
    journal.propose('test', candidate, hypothesis='test', change='test', resources=Resources(0, 0))
    journal.begin('pending', 'test', split='train', dataset_id='train', subset_id='all', conditions_id='fixed')
    with pytest.raises(ValueError, match='Finish running evaluations'):
        isolate_journal(tmp_path)
    assert not (tmp_path / 'search.sqlite3').is_symlink()


def test_empty_journal_path_does_not_create_a_new_database(tmp_path):
    with pytest.raises(ValueError, match='Prepare the canonical journal'):
        isolate_journal(tmp_path)
    assert not (tmp_path / 'search.sqlite3').exists()


def test_workspace_and_journal_from_different_campaigns_cannot_be_combined(agent_inputs, tmp_path):
    args, _ = agent_inputs
    other = tmp_path / 'other-journal'
    other.mkdir()
    Journal.create(other / 'search.sqlite3', max_solutions=3)
    args.journal_dir = other
    with OperatorAccess(args, start=False) as access, pytest.raises(ValueError, match='another campaign'):
        docker_command(args, access)
