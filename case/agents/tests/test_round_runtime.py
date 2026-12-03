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
from case.agents.round_runtime import (
    CampaignRounds,
    parse_agent_result,
    public_result,
    validated_agent_result,
)


def test_framework_footer_is_separate_from_the_exact_final_model_json():
    content = '{"status":"complete","summary":"trained"}'
    advisory = 'File mutation verification: patch failed for candidate/train.py'
    result = {'final_response': content + '\n\n' + advisory,
              'messages': [{'role': 'assistant', 'content': content, 'finish_reason': 'stop'}]}
    assert parse_agent_result(result) == ({'status': 'complete', 'summary': 'trained'}, [advisory])


@pytest.mark.parametrize('control', ['\n', '\r', '\t', '\r\n'])
def test_unescaped_text_controls_are_repaired_without_changing_review_fields(control):
    text = '{"verdict":"approve","summary":"first' + control + 'second"}'
    result = {'completed': True, 'failed': False, 'final_response': text}
    parsed, notices = validated_agent_result('reviewer', result)
    assert parsed == {'verdict': 'approve', 'summary': 'first' + control + 'second'}
    assert len(notices) == 1 and 'LF/CR/TAB' in notices[0]
    assert result['final_response'] == text


def test_control_repair_also_preserves_the_exact_hermes_advisory():
    content = '{"verdict":"reject","summary":"first\nsecond"}'
    footer = 'Framework: a file operation failed.'
    parsed, notices = parse_agent_result({'final_response': content + '\n\n' + footer,
        'messages': [{'role': 'assistant', 'content': content, 'finish_reason': 'stop'}]})
    assert parsed == {'verdict': 'reject', 'summary': 'first\nsecond'}
    assert notices[-1] == footer and len(notices) == 2


@pytest.mark.parametrize('text', [
    '{"verdict":"approve","summary":"first\nsecond"',
    '{"verdict":"approve","summary":"first\nsecond"}\n{"verdict":"reject"}',
    '{"verdict":"approve","summary":"first\nsecond"} trailing prose',
    '{"verdict":"approve","summary":"first\nsecond\x00"}',
])
def test_control_repair_never_fixes_structure_or_discards_extra_content(text):
    with pytest.raises(json.JSONDecodeError):
        parse_agent_result({'final_response': text})


def test_control_repair_does_not_bypass_the_review_schema_or_completion():
    for completed, text in [(False, '{"verdict":"approve","summary":"a\nb"}'),
                            (True, '{"verdict":"approve\nreject","summary":"a\nb"}'),
                            (True, '{"verdict":"approve","summary":123,"note":"a\nb"}')]:
        with pytest.raises(ValueError):
            validated_agent_result('reviewer', {'completed': completed, 'final_response': text})


@pytest.mark.parametrize('message', [
    {'role': 'assistant', 'content': '{"status":"complete"}\n\n{"status":"failed"}', 'finish_reason': 'stop'},
    {'role': 'assistant', 'content': '{"status":"complete"}', 'finish_reason': 'length'},
    {'role': 'tool', 'content': '{"status":"complete"}', 'finish_reason': 'stop'},
    {'role': 'assistant', 'content': '{"status":"complete"}', 'finish_reason': 'stop', 'tool_calls': [{}]},
])
def test_footer_handling_does_not_accept_ambiguous_or_incomplete_model_output(message):
    with pytest.raises(json.JSONDecodeError):
        parse_agent_result({'final_response': message['content'] + '\n\nfooter', 'messages': [message]})


def test_footer_handling_requires_the_exact_model_response_prefix():
    with pytest.raises(json.JSONDecodeError):
        parse_agent_result({'final_response': '{"status":"failed"}\n\nfooter', 'messages': [
            {'role': 'assistant', 'content': '{"status":"complete"}', 'finish_reason': 'stop'},
        ]})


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


@pytest.mark.parametrize('role,key,value', [('researcher', 'status', 'complete'), ('reviewer', 'verdict', 'approve')])
def test_agent_preserves_framework_advisories_and_original_response_without_another_model_call(
        campaign, tmp_path, role, key, value):
    runtime, _ = campaign
    content = json.dumps({key: value, 'summary': 'findings'})
    footer = 'File-mutation warning: candidate/train.py patch was not applied'
    result = {'completed': True, 'failed': False, 'final_response': content + '\n\n' + footer,
              'messages': [{'role': 'assistant', 'content': content, 'finish_reason': 'stop'}]}
    agent = SimpleNamespace(_ar12_seeded_tool='seeded_python_test', _ar12_read_only_review=True,
                            run_conversation=Mock(return_value=result), close=Mock())
    runtime.factory = Mock(return_value=agent)
    parsed = runtime._agent(role, 'test', tmp_path, 'same assignment')
    assert parsed[key] == value and parsed['framework_notices'] == [footer]
    assert footer in parsed['summary']
    receipt = json.loads((tmp_path / f'agent-responses/{role}/000001.json').read_text())
    assert receipt['final_response'] == result['final_response']
    assert receipt['last_message']['content'] == content and receipt['framework_notices'] == [footer]
    agent.run_conversation.assert_called_once()
    agent.close.assert_called_once()
    if role == 'reviewer':
        assert runtime.factory.call_args.kwargs['toolsets'] == ['file']
        assert 'Do not execute or import candidate' in agent.run_conversation.call_args.args[0]


def test_invalid_response_is_preserved_before_checkpoint_rejection(campaign, tmp_path):
    runtime, _ = campaign
    result = {'completed': True, 'failed': False,
              'final_response': '{"status":"complete","summary":"first"}\n{"status":"failed"}'}
    checkpoint = Mock()
    agent = SimpleNamespace(_ar12_seeded_tool='seeded_python_test', _ar12_checkpoint=checkpoint,
                            run_conversation=Mock(return_value=result), close=Mock())
    runtime.factory = Mock(return_value=agent)
    for _ in range(2):
        with pytest.raises(json.JSONDecodeError):
            runtime._agent('researcher', 'test', tmp_path, 'same assignment')
    receipts = sorted((tmp_path / 'agent-responses/researcher').glob('*.json'))
    assert len(receipts) == 2
    assert all(json.loads(path.read_text())['final_response'] == result['final_response'] for path in receipts)
    assert all('Extra data' in json.loads(path.read_text())['validation_error'] for path in receipts)
    assert checkpoint.reject_result.call_count == 2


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
    batch = {}

    def request(method, url, token, payload=None, **kwargs):
        requests.append(method)
        if method == 'POST':
            bundle = Submission.model_validate(payload)
            batch['digest'] = bundle.digest()
            return {'status': 'running', 'evaluation_id': batch['digest']}
        return {'status': 'complete', 'evaluation_id': batch['digest'],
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
    registered = journal.export()['candidates'][0]['digest']

    def request(method, url, token, payload):
        bundle = Submission.model_validate(payload)
        assert bundle.candidates[0].digest() == registered
        return {'status': 'complete', 'evaluation_id': bundle.digest(),
                'scores': [{'candidate_id': 'candidate', 'score': 0.5}]}

    monkeypatch.setattr(module, 'request', request)
    assert runtime.public(task, directory) == {'status': 'complete', 'score': 0.5}
    assert (directory / 'public-snapshot-interrupted-1/solve.py').read_text() == '# modified'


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


def test_planner_receives_public_feedback_without_executable_tools(campaign, tmp_path, monkeypatch):
    runtime, journal = campaign
    register(runtime, journal, tmp_path, 'parent')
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
    assert runtime.plan(feedback, 1, 2)[0]['parents'] == ['parent']
    assert create.call_count == 1
    with pytest.raises(ValueError, match='different round inputs'):
        runtime.plan(feedback, 2, 2)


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


def test_accepted_public_submission_survives_a_controller_crash(campaign, tmp_path, monkeypatch):
    class Crash(BaseException):
        pass

    runtime, journal = campaign
    task, directory = register(runtime, journal, tmp_path)
    batches = []
    evaluations = set()

    def request(method, url, token, payload):
        bundle = Submission.model_validate(payload)
        digest = bundle.digest()
        batches.append(digest)
        first = digest not in evaluations
        evaluations.add(digest)
        return ({'status': 'running', 'evaluation_id': digest} if first else {
            'status': 'complete', 'evaluation_id': digest,
            'scores': [{'candidate_id': 'candidate', 'score': 0.45}],
        })

    def crash(_):
        raise Crash()

    monkeypatch.setattr(module, 'request', request)
    monkeypatch.setattr(module.time, 'sleep', crash)
    with pytest.raises(Crash):
        runtime.public(task, directory)
    assert len(journal.status()['running']) == 1
    assert runtime.public(task, directory) == {'status': 'complete', 'score': 0.45}
    assert len(evaluations) == 1
    assert batches[0] == batches[1]
    assert len(journal.export()['measurements']) == 1


def test_interrupted_snapshot_restore_never_publishes_a_partial_package(campaign, tmp_path, monkeypatch):
    class Crash(BaseException):
        pass

    runtime, journal = campaign
    task, directory = register(runtime, journal, tmp_path)
    restore = journal.restore
    target = directory / 'public-snapshot'

    def incomplete(identifier, staging):
        staging.mkdir()
        (staging / 'solve.py').write_text('partial')
        raise Crash()

    monkeypatch.setattr(journal, 'restore', incomplete)
    with pytest.raises(Crash):
        runtime.snapshot(task['candidate_id'], target)
    assert not target.exists()
    monkeypatch.setattr(journal, 'restore', restore)
    runtime.snapshot(task['candidate_id'], target)
    assert (target / 'solve.py').read_text() == '# candidate\n'


def test_damaged_review_copy_cannot_reuse_an_unvalidated_cached_verdict(campaign, tmp_path):
    runtime, journal = campaign
    task, directory = register(runtime, journal, tmp_path)
    task['hypothesis'] = 'test'
    snapshot = directory / 'review-snapshot'
    snapshot.mkdir()
    (snapshot / 'solve.py').write_text('incomplete snapshot')
    cache = directory / 'agent-state/reviewer'
    cache.mkdir(parents=True)
    (cache / 'turn-0001.json').write_text('{"state":"complete"}')
    runtime._agent = Mock(return_value={'verdict': 'approve', 'summary': 'fresh review'})
    assert runtime.review(task, directory) == 'approve'
    assert (snapshot / 'solve.py').read_text() == '# candidate\n'
    assert not cache.exists()
    assert (directory / 'agent-state/reviewer-interrupted-1/turn-0001.json').exists()
    runtime._agent.assert_called_once()


def test_reviewer_without_read_only_dispatch_is_rejected(campaign, tmp_path):
    runtime, _ = campaign
    agent = SimpleNamespace(run_conversation=Mock(), close=Mock())
    runtime.factory = Mock(return_value=agent)
    with pytest.raises(RuntimeError, match='read-only tools'):
        runtime._agent('reviewer', 'candidate', tmp_path, 'Review')
    agent.run_conversation.assert_not_called()
    agent.close.assert_called_once()


def test_controller_saves_review_markdown_and_preserves_earlier_notes(campaign, tmp_path):
    runtime, journal = campaign
    task, directory = register(runtime, journal, tmp_path)
    task['hypothesis'] = 'test'
    report = runtime.campaign / 'board/reviews/candidate.md'
    report.parent.mkdir(parents=True)
    report.write_text('Earlier reviewer notes')
    runtime._agent = Mock(return_value={'verdict': 'approve', 'summary': 'Source and train evidence checked.'})
    assert runtime.review(task, directory) == 'approve'
    assert 'Source and train evidence checked.' in report.read_text()
    assert journal.export()['candidates'][0]['digest'] in report.read_text()
    assert (directory / 'review-notes/000001.md').read_text() == 'Earlier reviewer notes'
    assert json.loads((directory / 'review.json').read_text())['verdict'] == 'approve'
    assert runtime.review(task, directory) == 'approve'
    runtime._agent.assert_called_once()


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
