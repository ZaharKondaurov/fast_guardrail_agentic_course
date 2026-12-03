"""Recover the same hypothesis after crashes between model/tool/controller boundaries."""

import json
import sys
from types import SimpleNamespace

import pytest

from case.agents.checkpoints import ConversationCheckpoint, history_copy
from case.agents.seeded_execution import SeededExecution
from case.agents.usage import summarize


class Crash(BaseException):
    pass


def test_lazy_hermes_message_lists_are_materialized_before_serializing():
    class LazyHistory(list):
        def __iter__(self):
            return iter([{'role': 'user', 'content': 'preserve this', '_db_marker': 1}])

    assert history_copy(LazyHistory()) == [{'role': 'user', 'content': 'preserve this'}]


def attach(agent, directory):
    checkpoint = ConversationCheckpoint(directory / 'agent-state', {'role': 'researcher', 'seed': 17},
                                        task_directory=directory)
    checkpoint.install(agent)
    return checkpoint


class Agent:
    def __init__(self, actions, *, crash=False, execution=None):
        self.actions, self.crash, self.execution = actions, crash, execution

    def _persist_session(self, messages, *_):
        pass

    def _execute_tool_calls(self, message, messages, *_):
        for call in message.tool_calls:
            name = call.function.name
            self.actions.append(name)
            if name == 'seeded_python_test' and self.execution:
                value = self.execution.handle(json.loads(call.function.arguments))
                if self.crash:
                    raise Crash()
            elif name == 'train' and self.crash:
                raise Crash()
            else:
                value = json.dumps({'done': name})
            messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': value})

    def run_conversation(self, prompt, **kwargs):
        history = kwargs.get('conversation_history')
        if history:
            self.history = history
            assert any(row.get('tool_call_id') == 'first' for row in history)
            self.actions.append('continue')
        else:
            history = [{'role': 'user', 'content': prompt}]
            arguments = {'argv': ['-c', 'from pathlib import Path; Path("weights").write_text("trained")']}
            names = ['write_file', 'seeded_python_test' if self.execution else 'train']
            calls = [{'id': identifier, 'type': 'function',
                      'function': {'name': name, 'arguments': json.dumps(arguments)}}
                     for identifier, name in zip(['first', 'second'], names, strict=True)]
            history.append({'role': 'assistant', 'content': None, 'tool_calls': calls})
            native = SimpleNamespace(tool_calls=[SimpleNamespace(
                id=call['id'], function=SimpleNamespace(**call['function'])) for call in calls])
            self._execute_tool_calls(native, history, 'task')
        history.append({'role': 'assistant', 'content': '{"status":"complete"}'})
        self._persist_session(history)
        return {'completed': True, 'messages': history, 'final_response': '{"status":"complete"}'}


def test_completed_tools_and_conversation_are_not_restarted(tmp_path):
    actions = []
    first = Agent(actions, crash=True)
    attach(first, tmp_path)
    with pytest.raises(Crash):
        first.run_conversation('same hypothesis')
    assert actions == ['write_file', 'train']
    resumed = Agent(actions)
    attach(resumed, tmp_path)
    result = resumed.run_conversation('same hypothesis')
    assert result['completed']
    assert actions == ['write_file', 'train', 'continue']
    missing = next(row for row in resumed.history if row.get('tool_call_id') == 'second')
    assert 'interrupted' in json.loads(missing['content'])['error']
    third = Agent(actions)
    attach(third, tmp_path)
    assert third.run_conversation('same hypothesis')['final_response'] == result['final_response']
    assert actions == ['write_file', 'train', 'continue']


def test_finished_training_is_recovered_when_hermes_result_was_lost(tmp_path):
    actions = []
    execution = SeededExecution(tmp_path, 17, python=sys.executable)
    first = Agent(actions, crash=True, execution=execution)
    attach(first, tmp_path)
    with pytest.raises(Crash):
        first.run_conversation('train once')
    assert (tmp_path / 'weights').read_text() == 'trained'
    resumed = Agent(actions, execution=execution)
    attach(resumed, tmp_path)
    resumed.run_conversation('train once')
    response = next(row for row in resumed.history if row.get('tool_call_id') == 'second')
    assert json.loads(response['content'])['exit_code'] == 0
    assert actions.count('seeded_python_test') == 1
    assert len(list((tmp_path / 'seeded-executions').glob('*/record.json'))) == 1


def test_interrupted_malformed_tool_arguments_do_not_prevent_recovery(tmp_path):
    checkpoint = attach(Agent([]), tmp_path)
    checkpoint.state = {'pending': {'id': 'call', 'execution_before': 0}}
    result = checkpoint._recover_tool({'id': 'call', 'function': {
        'name': 'seeded_python_test', 'arguments': '{',
    }})
    assert 'invalid JSON arguments' in result['error']


def test_checkpoint_refuses_different_seed(tmp_path):
    attach(Agent([]), tmp_path)
    with pytest.raises(ValueError, match='different campaign'):
        ConversationCheckpoint(tmp_path / 'agent-state', {'role': 'researcher', 'seed': 18},
                               task_directory=tmp_path)


def test_invalid_completed_response_can_be_corrected_without_repeating_tools(tmp_path):
    actions = []
    first = Agent(actions)
    checkpoint = attach(first, tmp_path)
    first.run_conversation('same task')
    checkpoint.reject_result('Expected summary')
    rejected = json.loads((tmp_path / 'agent-state/turn-0001.json').read_text())
    assert rejected['state'] == 'failed' and 'result' not in rejected
    assert rejected['rejected_results'][0]['validation_error'] == 'Expected summary'
    assert rejected['rejected_results'][0]['result']['final_response']
    second = Agent(actions)
    attach(second, tmp_path)
    second.run_conversation('same task')
    assert actions == ['write_file', 'train', 'continue']


def test_completed_response_can_be_revalidated_without_another_agent_call(tmp_path):
    from case.agents.round_runtime import validated_agent_result

    actions = []
    first = Agent(actions)
    checkpoint = attach(first, tmp_path)
    first.run_conversation('same task')
    raw = {'completed': True, 'failed': False,
           'final_response': '{"status":"complete","summary":"first\nsecond"}'}
    checkpoint.state.update(result=raw, last_result=raw)
    checkpoint.reject_result('Invalid control character')

    class NoModelCall(Agent):
        def run_conversation(self, prompt, **kwargs):
            raise AssertionError('The completed response must be reused')

    resumed = NoModelCall(actions)
    checkpoint = attach(resumed, tmp_path)
    assert checkpoint.revalidate_result(lambda result: validated_agent_result('researcher', result),
                                        reason='controller_json_string_escaping')
    result = resumed.run_conversation('same task')
    assert result == raw and actions == ['write_file', 'train']
    state = json.loads((tmp_path / 'agent-state/turn-0001.json').read_text())
    assert state['rejected_results'][0]['result'] == raw
    assert state['revalidations'][0]['previous_validation_error'] == 'Invalid control character'
    assert state['state'] == 'complete' and 'validation_error' not in state


def test_revalidation_cannot_promote_a_response_that_still_fails_schema_validation(tmp_path):
    from case.agents.round_runtime import validated_agent_result

    checkpoint = attach(Agent([]), tmp_path)
    path = tmp_path / 'agent-state/turn-0001.json'
    path.write_text(json.dumps({'state': 'failed', 'validation_error': 'Invalid control character',
        'last_result': {'completed': True, 'final_response': '{"verdict":"unknown","summary":"a\nb"}'}}))
    before = path.read_bytes()
    assert not checkpoint.revalidate_result(lambda result: validated_agent_result('reviewer', result), reason='test')
    assert path.read_bytes() == before


def test_revalidation_cannot_override_a_nonformat_rejection(tmp_path):
    checkpoint = attach(Agent([]), tmp_path)
    path = tmp_path / 'agent-state/turn-0001.json'
    path.write_text(json.dumps({'state': 'failed', 'validation_error': 'Policy violation',
        'last_result': {'completed': True, 'final_response': '{"verdict":"approve","summary":"valid JSON"}'}}))
    before = path.read_bytes()
    assert not checkpoint.revalidate_result(lambda result: None, reason='test')
    assert path.read_bytes() == before


@pytest.mark.parametrize('legacy_receipt', [False, True, 'after_transport_error'])
def test_reasoning_exhaustion_resumes_with_one_shot_reasoning_disabled_and_no_retraining(tmp_path, legacy_receipt):
    actions = []
    first = Agent(actions)
    checkpoint = attach(first, tmp_path)
    first.run_conversation('same task')
    failure = {'completed': False, 'final_response': (
        '⚠️ **No visible answer was produced.** The model hit its output-token limit on every '
        'continuation attempt — its reasoning consumed the entire budget each time.')}
    checkpoint.state.update(state='failed')
    checkpoint.state.pop('result', None)
    if legacy_receipt:
        checkpoint.state.pop('last_result', None)
        receipt = tmp_path / 'agent-responses/researcher/000002.json'
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps(failure))
        if legacy_receipt == 'after_transport_error':
            (receipt.parent / '000003.json').write_text(json.dumps({
                'completed': False, 'final_response': 'model gateway request failed',
            }))
    else:
        checkpoint.state['last_result'] = failure
    checkpoint._save()

    class Resume(Agent):
        def run_conversation(self, prompt, **kwargs):
            recovery = self._ar12_reasoning_recovery
            assert recovery.prepare({})['reasoning_effort'] == 'none'
            assert json.loads(checkpoint.path.read_text())['reasoning_attempts'] == {
                'max_requests': 3, 'none_requests': 1,
            }
            return super().run_conversation(prompt, **kwargs)

    resumed = Resume(actions)
    attach(resumed, tmp_path)
    assert resumed.run_conversation('same task')['completed']
    assert actions == ['write_file', 'train', 'continue']


@pytest.mark.parametrize('attempts', [1, 2, 3, 4])
def test_request_allowance_survives_interruption_without_resetting(tmp_path, attempts):
    class Interrupted(Agent):
        def run_conversation(self, prompt, **kwargs):
            recovery = self._ar12_reasoning_recovery
            for _ in range(attempts):
                recovery.prepare({})
            raise Crash()

    first = Interrupted([])
    attach(first, tmp_path)
    with pytest.raises(Crash):
        first.run_conversation('review')

    class Resume(Agent):
        def run_conversation(self, prompt, **kwargs):
            recovery = self._ar12_reasoning_recovery
            remaining = ['max'] * max(3 - attempts, 0) + (['none'] if attempts < 4 else [])
            assert [recovery.prepare({})['reasoning_effort'] for _ in remaining] == remaining
            with pytest.raises(RuntimeError, match='assignment remains unfinished'):
                recovery.prepare({})
            return {'completed': False, 'messages': [], 'final_response': 'unfinished'}

    resumed = Resume([])
    checkpoint = attach(resumed, tmp_path)
    assert not resumed.run_conversation('review')['completed']
    assert checkpoint.state['reasoning_attempts'] == {'max_requests': 3, 'none_requests': 1}


def test_unrelated_transport_failure_does_not_disable_reasoning_on_resume(tmp_path):
    actions = []
    checkpoint = attach(Agent(actions), tmp_path)
    checkpoint.state = {'last_result': {'completed': False, 'final_response': 'model gateway request failed'}}
    assert not checkpoint._reasoning_exhausted()


def test_final_reply_survives_crash_before_result_receipt(tmp_path):
    class FinalAgent(Agent):
        def run_conversation(self, prompt, **_):
            self._persist_session([{'role': 'user', 'content': prompt},
                                   {'role': 'assistant', 'content': '{"verdict":"approve"}'}])
            raise Crash()

    first = FinalAgent([])
    attach(first, tmp_path)
    with pytest.raises(Crash):
        first.run_conversation('review')
    resumed = FinalAgent([])
    attach(resumed, tmp_path)
    assert resumed.run_conversation('review')['final_response'] == '{"verdict":"approve"}'


def test_partial_usage_tail_does_not_block_resume_or_fabricate_zero_usage(tmp_path):
    (tmp_path / 'run.usage.jsonl').write_text(
        '{"event":"model","role":"researcher","task":"one","seconds":1,"total_tokens":5}\n'
        '{"event":"model","role":"researcher","task":'
    )
    rows = summarize(tmp_path)
    assert rows[0]['known_tokens'] == 5
    assert rows[1]['role'] == 'unattributed'
    assert rows[1]['calls_without_usage'] == 1


@pytest.mark.parametrize('hard_interrupt', [False, True])
def test_api_failure_cannot_roll_back_already_completed_tool_history(tmp_path, hard_interrupt):
    class Failure(Agent):
        def run_conversation(self, prompt, **kwargs):
            super().run_conversation(prompt, **kwargs)
            old_prefix = [{'role': 'user', 'content': prompt}]
            self._persist_session(old_prefix)
            if hard_interrupt:
                raise Crash()
            return {'completed': False, 'failed': True, 'messages': old_prefix}

    actions = []
    first = Failure(actions)
    attach(first, tmp_path)
    if hard_interrupt:
        with pytest.raises(Crash):
            first.run_conversation('same task')
    else:
        assert first.run_conversation('same task')['failed']
    resumed = Agent(actions)
    attach(resumed, tmp_path)
    resumed.run_conversation('same task')
    assert actions == ['write_file', 'train', 'continue']
    assert any(row.get('tool_call_id') == 'second' for row in resumed.history)


def test_two_agents_cannot_resume_the_same_conversation_concurrently(tmp_path):
    second = Agent([])
    attach(second, tmp_path)

    class Active(Agent):
        def run_conversation(self, prompt, **kwargs):
            with pytest.raises(RuntimeError, match='Another agent'):
                second.run_conversation(prompt)
            return {'completed': True, 'final_response': 'done', 'messages': []}

    first = Active([])
    attach(first, tmp_path)
    assert first.run_conversation('task')['completed']
