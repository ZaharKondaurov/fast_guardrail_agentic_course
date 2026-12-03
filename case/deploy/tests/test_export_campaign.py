"""Archive completed round campaigns without exposing operator records to agents."""

import json
import subprocess
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from evaluator.client import pack_candidate
from evaluator.contracts import Submission
from evaluator.search import Journal, Resources

from case.deploy import agents
from case.deploy import export_campaign as module
from case.deploy.agent_journal import isolate_journal
from case.deploy.export_campaign import export_campaign


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def completed(tmp_path, monkeypatch):
    """A round campaign including a rejected proposal and an unavailable snapshot."""
    campaign = tmp_path / 'campaign'
    workspace = campaign / '.run/agent-workspace'
    agent = workspace / 'campaign'
    put(campaign / 'runtime.json', {'private_required': True, 'release_id': 'test-release'})
    put(campaign / 'metric/metric.json', {'version': 'test-v1', 'direction': 'maximize'})
    (campaign / 'campaign.md').write_text('Campaign conditions')
    journal = Journal.create(campaign / '.run/search.sqlite3', max_solutions=3)
    source = tmp_path / 'candidate'
    source.mkdir()
    (source / 'solve.py').write_text('print(0)')
    for identifier in ('winner', 'rejected'):
        journal.propose(identifier, source, hypothesis='Try feature', change='Add feature',
                        resources=Resources(5, 1))
    journal.propose('../unavailable', tmp_path / 'missing', hypothesis='Failed attempt',
                    change='No package', resources=Resources(1, 1))
    bundle = Submission(candidates=[pack_candidate('winner', source)])
    journal.begin('public-winner', 'winner', split='public', dataset_id='public',
                  subset_id='all', conditions_id='test-v1')
    journal.finish('public-winner', score=0.7)
    journal.finalize(bundle)
    tasks = [{'candidate_id': name, 'hypothesis': 'Try feature', 'change': 'Add feature',
              'parents': [], 'evaluation': {'review': verdict}}
             for name, verdict in [('winner', 'approve'), ('rejected', 'reject')]]
    put(agent / 'board/rounds/round-0001.json', {'number': 1, 'phase': 'complete', 'tasks': tasks})
    for task in tasks:
        folder = agent / 'board/rounds/round-0001' / task['candidate_id']
        put(folder / 'review.json', {'verdict': task['evaluation']['review'], 'summary': 'Reason'})
        (folder / 'notes.md').write_text('Research notes')
        (folder / 'candidate').mkdir()
        (folder / 'candidate/solve.py').write_text('MUTABLE, not the registered snapshot')
    (agent / 'report.md').write_text('Final report')
    private = tmp_path / 'closed/private'
    record = {'status': 'complete', 'batch_digest': bundle.digest(), 'release_id': 'test-release',
              'provenance': {'split': 'private', 'metric': {'version': 'test-v1'}},
              'candidates': [{'id': c.id, 'digest': c.digest(), 'path': '/secret/path'}
                             for c in bundle.candidates],
              'scores': [{'candidate_id': 'winner', 'digest': bundle.candidates[0].digest(),
                          'score': 0.8, 'statistics': {'f1': 0.9, 'p99_ms': 5.1}}],
              'winners': ['winner']}
    record_path = private / ('a' * 64) / 'record.json'
    put(record_path, record)
    public_record = {**record, 'provenance': {'split': 'public', 'metric': {'version': 'test-v1'}}}
    public_record.pop('winners')
    public_record['scores'] = [{**record['scores'][0], 'score': 0.7}]
    put(private.parent / 'public' / ('b' * 64) / bundle.digest() / 'record.json', public_record)
    put(record_path.parent / 'details/winner.json', {'examples': ['PRIVATE RAW INPUT'],
                                                  'aggregation': {'score': 0.8}})
    (private / 'submit-token').write_text('SECRET')
    monkeypatch.setattr('case.deploy.export_campaign.write_score_curves', lambda *_: None)
    return campaign, workspace, private, record_path, bundle


def test_round_archive_contains_final_metrics_and_failed_attempts(completed):
    campaign, workspace, private, _, bundle = completed
    output = campaign / 'exports' / bundle.digest()
    export_campaign(campaign, output, workspace=workspace, private_state=private,
                    public_state=private.parent / 'public', operator=True)
    assert (output.stat().st_mode & 0o777) == 0o700
    assert (output / 'report.md').read_text() == 'Final report'
    assert (output / 'campaign.md').exists()
    assert (output / 'board/rounds/round-0001/rejected/review.json').exists()
    assert not (output / 'board/rounds/round-0001/winner/candidate').exists()
    assert (output / 'finalists/winner/solve.py').read_text() == 'print(0)'
    assert json.loads((output / 'finalists.json').read_text()) == bundle.model_dump(mode='json')
    final = json.loads((output / 'final-evaluation.json').read_text())
    assert final['scores'][0]['statistics'] == {'f1': 0.9, 'p99_ms': 5.1}
    assert final['winners'] == ['winner']
    public = json.loads(next((output / 'operator/public').glob('*.json')).read_text())
    assert public['scores'][0]['score'] == 0.7
    assert len(json.loads((output / 'hypotheses.json').read_text())) == 3
    snapshots = json.loads((output / 'snapshot-index.json').read_text())
    assert snapshots[-1]['status'] == 'unavailable'
    with ZipFile(output / 'snapshots.zip') as archive:
        assert len(archive.namelist()) == 2
        assert all('..' not in name.split('/') for name in archive.namelist())
    for path in output.rglob('*'):
        if path.is_file() and path.suffix != '.zip':
            assert 'PRIVATE RAW INPUT' not in path.read_text()
            assert 'SECRET' not in path.read_text()
    assert not (workspace / 'campaign/final-evaluation.json').exists()
    # Retries retain the same complete archive.
    export_campaign(campaign, output, workspace=workspace, private_state=private, operator=True)


def test_raw_model_traces_are_exported_only_for_the_operator(completed):
    campaign, workspace, private, _, bundle = completed
    trace = campaign / '.run/model-traces/session/request/response.body'
    trace.parent.mkdir(parents=True)
    trace.write_text('{"choices":[{"finish_reason":"length"}]}')
    put(workspace / 'campaign/finalists.json', bundle.model_dump(mode='json'))
    public = campaign / 'artifacts'
    export_campaign(campaign, public)
    assert not (public / 'operator/model-traces').exists()
    output = campaign / 'exports/operator'
    export_campaign(campaign, output, workspace=workspace, private_state=private, operator=True)
    assert (output / 'operator/model-traces/session/request/response.body').read_bytes() == trace.read_bytes()
    assert 'operator/model-traces/session/request/response.body' in json.loads(
        (output / 'manifest.json').read_text())['files']


@pytest.mark.parametrize('field,value', [('status', 'running'), ('batch_digest', 'wrong'),
                                        ('release_id', 'other-campaign')])
def test_incomplete_or_foreign_private_results_are_not_published(completed, field, value):
    campaign, workspace, private, record_path, _ = completed
    record = json.loads(record_path.read_text())
    record[field] = value
    put(record_path, record)
    output = campaign / 'exports/final'
    with pytest.raises(ValueError):
        export_campaign(campaign, output, workspace=workspace, private_state=private, operator=True)
    assert not output.exists()


def test_operator_output_cannot_be_inside_agent_workspace(completed):
    campaign, workspace, private, _, _ = completed
    with pytest.raises(ValueError, match='outside'):
        export_campaign(campaign, workspace / 'campaign/results/export', workspace=workspace,
                        private_state=private, operator=True)


@pytest.mark.parametrize('operator', [False, True])
def test_cli_default_exports_outside_run_and_separates_shareable_artifacts(completed, monkeypatch, operator):
    campaign, _, _, _, bundle = completed
    captured = []
    monkeypatch.setattr(module, 'export_campaign', lambda campaign, output, **kwargs: captured.append(output) or output)
    monkeypatch.setattr('sys.argv', ['export_campaign', '--campaign', str(campaign),
                                     *(['--operator'] if operator else [])])
    module.main()
    expected = campaign / 'exports'
    if not operator:
        expected /= 'shareable'
    assert captured == [expected / bundle.digest()]


@pytest.mark.parametrize('operator', [False, True])
def test_explicit_export_inside_run_is_rejected_without_writing(completed, operator):
    campaign, workspace, private, _, _ = completed
    output = campaign / '.run/exports/forbidden'
    with pytest.raises(ValueError, match='outside.*.run'):
        export_campaign(campaign, output, workspace=workspace,
                        private_state=private if operator else None, operator=operator)
    assert not output.exists()


def test_public_only_legacy_export_and_no_overwrite(completed):
    campaign, workspace, _, _, bundle = completed
    put(workspace / 'campaign/finalists.json', bundle.model_dump(mode='json'))
    output = campaign / 'artifacts'
    export_campaign(campaign, output)
    assert not (output / 'final-evaluation.json').exists()
    assert json.loads((output / 'manifest.json').read_text())['visibility'] == 'shareable'
    (output / 'manifest.json').unlink()
    with pytest.raises(FileExistsError):
        export_campaign(campaign, output)


def test_private_is_not_required_and_real_curve_data_is_written(completed, monkeypatch):
    campaign, workspace, _, _, bundle = completed
    put(campaign / 'runtime.json', {'private_required': False, 'release_id': 'test-release'})
    put(workspace / 'campaign/finalists.json', bundle.model_dump(mode='json'))
    from case.deploy.score_curves import write_score_curves
    monkeypatch.setattr('case.deploy.export_campaign.write_score_curves', write_score_curves)
    output = campaign / 'exports/no-private'
    export_campaign(campaign, output, operator=True)
    assert json.loads((output / 'final-evaluation.json').read_text())['status'] == 'not_required'
    assert (output / 'score-public.svg').exists()
    assert json.loads((output / 'results/score-curves.json').read_text())['curves'][0]['final_quality'] == 0.7


def test_missing_public_records_prevent_incomplete_archive(completed):
    campaign, workspace, private, _, _ = completed
    public = private.parent / 'public'
    for path in public.rglob('record.json'):
        path.unlink()
    with pytest.raises(ValueError, match='missing completed'):
        export_campaign(campaign, campaign / 'exports/final', workspace=workspace,
                        private_state=private, public_state=public, operator=True)
    assert not (campaign / 'exports/final').exists()


def test_migrated_journal_and_unregistered_implementation_are_preserved(completed):
    campaign, workspace, private, _, _ = completed
    isolate_journal(campaign / '.run')
    source = workspace / 'campaign/board/rounds/round-0002/not-registered/candidate'
    source.mkdir(parents=True)
    (source / 'solve.py').write_text('partial implementation')
    put(workspace / 'campaign/board/rounds/round-0002.json', {
        'number': 2, 'phase': 'research', 'tasks': [{'candidate_id': 'not-registered',
                                                  'hypothesis': 'Unfinished idea', 'change': 'Partial'}],
    })
    output = campaign / 'exports/final'
    export_campaign(campaign, output, private_state=private, operator=True)
    assert (output / 'unfinished-implementations/round-0002/not-registered/solve.py').read_text() == (
        'partial implementation')
    assert len(json.loads((output / 'hypotheses.json').read_text())) == 4


def test_linked_artifact_is_rejected_without_publishing(completed):
    campaign, workspace, private, _, _ = completed
    (workspace / 'campaign/board/foreign.md').symlink_to(campaign / 'campaign.md')
    output = campaign / 'exports/final'
    with pytest.raises(ValueError, match='symlink'):
        export_campaign(campaign, output, private_state=private, operator=True)
    assert not output.exists()


@pytest.mark.parametrize('role,print_command,fails', [
    ('orchestrator', False, False), ('orchestrator', False, True),
    ('orchestrator', True, False), ('researcher', False, False),
])
def test_automatic_export_runs_only_after_success_and_gateway_shutdown(
        tmp_path, monkeypatch, role, print_command, fails):
    events = []
    origin = {'campaign': str(tmp_path / 'campaign'), 'runtime': {'private_required': True}}
    monkeypatch.setattr(agents, 'validate_workspace', lambda *_: origin)
    monkeypatch.setattr(agents, 'docker_command', lambda *_: ['docker', 'run'])

    class Access:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            events.append('open')
            return self

        def __exit__(self, *_):
            events.append('close')

    def run(command, **_kwargs):
        if command[0] == 'docker':
            events.append('agents')
            if fails:
                raise subprocess.CalledProcessError(1, command)
        else:
            assert events[-1] == 'close'
            assert command[command.index('--private-state') + 1] == str(tmp_path / 'closed/private')
            events.append('export')

    monkeypatch.setattr(agents, 'OperatorAccess', Access)
    monkeypatch.setattr(agents.subprocess, 'run', run)
    args = SimpleNamespace(role=role, print_command=print_command, private_config=True,
                           private_state=tmp_path / 'closed/private', public_url='http://public',
                           public_state=tmp_path / 'closed/public', artifacts_output=None,
                           workspace=tmp_path / 'workspace', journal_dir=tmp_path / 'journal')
    if fails:
        with pytest.raises(subprocess.CalledProcessError):
            agents.run_agents(args)
    else:
        agents.run_agents(args)
    assert ('export' in events) == (role == 'orchestrator' and not print_command and not fails)
