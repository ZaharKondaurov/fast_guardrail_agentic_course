"""Exercise public API submission and journaling without model or Docker calls."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from evaluator.contracts import Submission
from evaluator.search import Journal, Resources
from evaluator.train import _digest

from case.agents import round_runtime as module
from case.agents.round_runtime import CampaignRounds, public_result


@pytest.fixture
def campaign(tmp_path):
    journal = Journal.create(tmp_path / 'journal.sqlite', max_solutions=4)
    (tmp_path / 'campaign.md').write_text('Test campaign')
    runtime = CampaignRounds(
        campaign=tmp_path, journal=journal, config={
            'release_id': 'release', 'dataset_id': 'train',
            'public_dataset_id': 'public', 'conditions_id': 'fixed-v1',
        }, factory=Mock(), model='unused', prompt='unused', train_url=None,
        public_url='http://public.invalid', round_size=2, baselines=tmp_path / 'baselines',
    )
    return runtime, journal


def register(runtime, journal, tmp_path, identifier='candidate'):
    directory = tmp_path / identifier
    package = directory / 'candidate'
    package.mkdir(parents=True)
    (package / 'solve.py').write_text(f'# {identifier}\n')
    journal.propose(identifier, package, hypothesis='test', change='test', resources=Resources(0, 0))
    return {'candidate_id': identifier}, directory


def test_public_score_is_recorded_once_and_cached_without_diagnostics(campaign, tmp_path, monkeypatch):
    runtime, journal = campaign
    task, directory = register(runtime, journal, tmp_path)
    requests = []

    def request(method, url, token, payload=None, **kwargs):
        requests.append(method)
        if method == 'POST':
            bundle = Submission.model_validate(payload)
            request.digest = bundle.digest()
            return {'status': 'running', 'evaluation_id': request.digest}
        return {'status': 'complete', 'evaluation_id': request.digest,
                'scores': [{'candidate_id': 'candidate', 'score': 0.25}]}

    monkeypatch.setattr(module, 'request', request)
    monkeypatch.setattr(module.time, 'sleep', lambda seconds: None)
    assert runtime.public(task, directory) == {'status': 'complete', 'score': 0.25}
    assert runtime.public(task, directory) == {'status': 'complete', 'score': 0.25}
    assert requests == ['POST', 'GET']
    measurements = journal.export()['measurements']
    assert len(measurements) == 1
    assert measurements[0]['score'] == 0.25
    assert measurements[0]['evidence'] is None
    assert measurements[0]['solver'] is None
    assert json.loads((directory / 'public.json').read_text()) == {'status': 'complete', 'score': 0.25}


def test_public_response_cannot_carry_operator_metrics():
    with pytest.raises(ValueError, match='Unexpected public'):
        public_result({'status': 'complete', 'evaluation_id': 'id', 'statistics': {'f1': 0.8},
                       'scores': [{'candidate_id': 'candidate', 'score': 0.5}]}, 'candidate', 'id')


def test_previous_public_measurement_is_reused_even_with_a_different_measurement_id(campaign, tmp_path, monkeypatch):
    runtime, journal = campaign
    task, directory = register(runtime, journal, tmp_path)
    journal.begin('previous-public', 'candidate', split='public', dataset_id='public',
                  subset_id='all', conditions_id='fixed-v1')
    journal.finish('previous-public', score=0.65)
    request = Mock()
    monkeypatch.setattr(module, 'request', request)
    assert runtime.public(task, directory) == {'status': 'complete', 'score': 0.65}
    assert len(journal.export()['measurements']) == 1
    request.assert_not_called()


def test_previous_train_subset_is_reused_without_repeating_valid_predictions(campaign, tmp_path):
    runtime, journal = campaign
    task, directory = register(runtime, journal, tmp_path)
    runtime.train_url = 'http://train.invalid'
    runtime.train_data = tmp_path / 'train-evaluation.jsonl'
    runtime.train_data.write_text('{"id": "one"}\n{"id": "two"}\n')
    original = tmp_path / 'original-train-result.json'
    original.write_text('{"split": "train", "metrics": {"score": 0.9}}')
    journal.begin('previous-train', 'candidate', split='train', dataset_id='train',
                  subset_id=_digest(['one', 'two']), conditions_id='fixed-v1')
    journal.finish('previous-train', score=0.9, solver=Resources(0, 1), judge=Resources(0, 1),
                   evidence={'record': str(original)})
    runtime._train_cli = Mock()
    runtime.train(task, directory)
    runtime._train_cli.assert_not_called()
    assert (directory / 'train-result.json').read_text() == original.read_text()


def test_public_failure_is_terminal_without_a_fabricated_zero(campaign, tmp_path, monkeypatch):
    runtime, journal = campaign
    task, directory = register(runtime, journal, tmp_path)

    def request(method, url, token, payload):
        return {'status': 'failed', 'evaluation_id': Submission.model_validate(payload).digest()}

    monkeypatch.setattr(module, 'request', request)
    assert runtime.public(task, directory) == {'status': 'failed'}
    measurement = journal.export()['measurements'][0]
    assert measurement['score'] is None
    assert measurement['error'] == 'evaluation_failed'


def test_low_train_score_never_filters_an_approved_candidate(campaign, tmp_path):
    runtime, _ = campaign
    runtime.train = Mock(return_value={'score': 0})
    runtime.review = Mock(return_value='approve')
    runtime.public = Mock(return_value={'status': 'complete', 'score': 0.2})
    result = runtime.evaluate({'candidate_id': 'weak-on-train'}, {}, tmp_path)
    runtime.public.assert_called_once()
    assert result['public']['score'] == 0.2


def test_rejected_candidate_is_explicitly_skipped(campaign, tmp_path):
    runtime, _ = campaign
    runtime.train = Mock()
    runtime.review = Mock(return_value='reject')
    runtime.public = Mock()
    assert runtime.evaluate({}, {}, tmp_path) == {'review': 'reject', 'public': {'status': 'skipped'}}
    runtime.public.assert_not_called()


def test_tampered_public_copy_is_not_submitted(campaign, tmp_path, monkeypatch):
    runtime, journal = campaign
    task, directory = register(runtime, journal, tmp_path)
    journal.restore('candidate', directory / 'public-snapshot')
    (directory / 'public-snapshot/solve.py').write_text('# modified')
    request = Mock()
    monkeypatch.setattr(module, 'request', request)
    with pytest.raises(ValueError, match='snapshot differs'):
        runtime.public(task, directory)
    request.assert_not_called()


def test_actual_round_runtime_feeds_public_scores_into_every_next_plan(campaign, monkeypatch):
    runtime, journal = campaign
    planned = []
    submitted = []

    def plan(feedback, count, number):
        planned.append([row['public'] for row in feedback])
        if number == 2:
            assert len(submitted) == 2
            assert planned[-1] == [{'status': 'complete', 'score': 0.1}] * 2
        return [{'hypothesis': 'test', 'parents': [], 'change': 'test'} for _ in range(count)]

    def research(task, directory):
        (directory / 'candidate').mkdir()
        (directory / 'candidate/solve.py').write_text(f'# {task["candidate_id"]}')
        return {'status': 'complete', 'summary': 'test',
                'resources': {'total_tokens': 0, 'seconds': 0, 'tokens_complete': True}}

    def request(method, url, token, payload):
        bundle = Submission.model_validate(payload)
        submitted.append(bundle.candidates[0].id)
        return {'status': 'complete', 'evaluation_id': bundle.digest(),
                'scores': [{'candidate_id': bundle.candidates[0].id, 'score': 0.1}]}

    runtime.plan, runtime.research = plan, research
    runtime.review = Mock(return_value='approve')
    monkeypatch.setattr(module, 'request', request)
    assert len(runtime.run()) == 4
    assert len(planned) == 2
    assert len(submitted) == 4
    assert len([row for row in journal.export()['measurements']
                if row['comparison']['split'] == 'public']) == 4


def test_planner_receives_public_feedback_without_executable_tools(campaign, monkeypatch):
    runtime, _ = campaign
    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=json.dumps({'hypotheses': [
            {'hypothesis': 'Improve the weak public result', 'parents': ['parent'], 'change': 'test'},
        ]})),
    )]))
    client = Mock()
    client.__enter__ = Mock(return_value=SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create),
    )))
    client.__exit__ = Mock(return_value=False)
    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(OpenAI=lambda: client))
    feedback = [{'candidate_id': 'parent', 'public': {'status': 'complete', 'score': 0.15}}]
    assert len(runtime.plan(feedback, 1, 2)) == 1
    arguments = create.call_args.kwargs
    assert (arguments['seed'], arguments['temperature'], arguments['top_p']) == (42, 0, 1)
    assert 'tools' not in arguments
    assert '"score": 0.15' in arguments['messages'][1]['content']
    runtime.factory.assert_not_called()


def test_prepared_baseline_seed_cannot_differ_from_campaign(campaign):
    runtime, _ = campaign
    runtime.config['seed'] = runtime.seed = 17
    baseline = runtime.baselines / 'matching'
    baseline.mkdir(parents=True)
    (baseline / 'solve.py').write_text('print(0)')
    (baseline / 'training-seed.json').write_text('{"seed": 42}')
    with pytest.raises(ValueError, match='seed differs'):
        runtime.run()


def test_researcher_factory_without_seeded_execution_is_rejected(campaign, tmp_path):
    runtime, _ = campaign
    agent = Mock()
    agent._ar12_seeded_tool = None
    runtime.factory.return_value = agent
    with pytest.raises(RuntimeError, match='controller-owned seeded'):
        runtime._agent('researcher', 'candidate', tmp_path, 'Implement a hypothesis')
    agent.run_conversation.assert_not_called()
    agent.close.assert_called_once()


def test_existing_candidates_get_public_feedback_before_any_new_hypothesis(campaign, tmp_path, monkeypatch):
    runtime, journal = campaign
    register(runtime, journal, tmp_path, 'old-candidate')
    runtime.plan = Mock(side_effect=RuntimeError('planning reached'))
    runtime.review = Mock(return_value='approve')
    submitted = []

    def request(method, url, token, payload):
        bundle = Submission.model_validate(payload)
        submitted.append(bundle.candidates[0].id)
        return {'status': 'complete', 'evaluation_id': bundle.digest(), 'scores': [
            {'candidate_id': bundle.candidates[0].id, 'score': 0.12},
        ]}

    monkeypatch.setattr(module, 'request', request)
    with pytest.raises(RuntimeError, match='planning reached'):
        runtime.run()
    assert submitted == ['old-candidate']
    assert runtime.plan.call_args.args[0][0]['public']['score'] == 0.12
