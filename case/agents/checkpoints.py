"""Durable conversation steps and tool receipts, scoped to one campaign role/task."""

import copy
import fcntl
import json
import threading
from pathlib import Path

from case.agents.checkpoint_io import save
from case.agents.reasoning_recovery import MAX_REASONING_REQUESTS, ReasoningRecovery
from case.agents.seeded_execution import read_execution_result


def json_value(value):
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    raise TypeError(f'Unsupported checkpoint value: {type(value).__name__}')


def history_copy(messages):
    # Materialize SDK/session-backed sequences before JSON encoding.
    materialized = [{key: value for key, value in message.items()} for message in messages]
    copied = json.loads(json.dumps(materialized, default=json_value, ensure_ascii=False, allow_nan=False))
    # Hermes DB markers belong to its old ephemeral session, never to the resumed session.
    return [{key: value for key, value in message.items() if not key.startswith('_')} for message in copied]


class ConversationCheckpoint:
    def __init__(self, directory: Path, identity: dict, *, task_directory: Path):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.task_directory = task_directory
        self.turn = 0
        self.state: dict = {}
        self.path = None
        self.lock = threading.RLock()
        contract = directory / 'identity.json'
        if contract.exists():
            if json.loads(contract.read_text()) != identity:
                raise ValueError('Agent checkpoint belongs to different campaign conditions')
        else:
            save(contract, identity)

    def _save(self, messages=None):
        if self.state is None or self.path is None:
            return
        if messages is not None:
            self.state['messages'] = history_copy(messages)
        save(self.path, self.state)

    def reject_result(self, reason):
        """A persisted model reply is not a completed task until its caller validates it."""
        if 'result' in self.state:
            self.state.setdefault('rejected_results', []).append({
                'validation_error': str(reason), 'result': self.state['result'],
            })
        self.state.update(state='failed', validation_error=str(reason))
        self.state.pop('result', None)
        self._save()

    def revalidate_result(self, validate, *, reason):
        """Recheck a complete reply rejected for control-character syntax, retaining original evidence."""
        with (self.directory / 'conversation.lock').open('a+b') as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('Another agent is using this conversation checkpoint') from error
            path = self.directory / f'turn-{self.turn + 1:04d}.json'
            if not path.exists():
                return False
            state = json.loads(path.read_text())
            result = state.get('last_result') or {}
            if (state.get('state') != 'failed'
                    or not str(state.get('validation_error', '')).startswith('Invalid control character')
                    or not result.get('completed') or result.get('failed')):
                return False
            try:
                validate(result)
            except (ValueError, TypeError):
                return False
            state.setdefault('revalidations', []).append({
                'reason': reason, 'previous_validation_error': state.pop('validation_error'),
            })
            state.update(state='complete', result=result)
            save(path, state)
            return True

    def _recover_tool(self, call):
        """A finished seeded command may have saved its own receipt before Hermes was killed."""
        pending = self.state.get('pending', {})
        if (call['id'] == pending.get('id')
                and call['function']['name'].startswith('seeded_python_')):
            try:
                arguments = json.loads(call['function']['arguments'])
            except (TypeError, ValueError):
                return {'error': 'Interrupted tool call had invalid JSON arguments; correct them before retrying.'}
            if not isinstance(arguments, dict):
                return {'error': 'Interrupted tool call arguments must be a JSON object.'}
            matches = []
            for path in (self.task_directory / 'seeded-executions').glob('*/record.json'):
                if not path.parent.name.isdigit() or int(path.parent.name) <= pending['execution_before']:
                    continue
                record = json.loads(path.read_text())
                if (record.get('argv') == arguments.get('argv')
                        and record.get('state') in {'complete', 'failed', 'timeout'}):
                    matches.append(path.parent)
            if len(matches) == 1:
                return read_execution_result(matches[0])
        return {'error': 'Execution was interrupted; its effects may be partial. Inspect the task files '
                         'and seeded-executions receipts before continuing. Do not repeat completed training. '
                         'Resume an unfinished training program from its saved model checkpoint when available.'}

    def _resume_history(self):
        # Hermes may return an older prefix after an API failure. Completed tool receipts win.
        messages = self.state.get('messages', [])
        receipts = self.state.get('tool_messages') or []
        if len(receipts) > len(messages):
            messages = receipts
        repaired = []
        index = 0
        while index < len(messages):
            message = messages[index]
            repaired.append(message)
            index += 1
            if message.get('role') != 'assistant' or not message.get('tool_calls'):
                continue
            replies = set()
            while index < len(messages) and messages[index].get('role') == 'tool':
                replies.add(messages[index].get('tool_call_id'))
                repaired.append(messages[index])
                index += 1
            for call in message['tool_calls']:
                if call['id'] not in replies:
                    repaired.append({'role': 'tool', 'tool_call_id': call['id'],
                                     'content': json.dumps(self._recover_tool(call), ensure_ascii=False)})
        return repaired

    def _reasoning_exhausted(self):
        def exhausted(result):
            text = result.get('final_response') or ''
            return (result.get('completed') is False and isinstance(text, str)
                    and 'No visible answer was produced' in text
                    and 'reasoning consumed the entire budget' in text)

        result = self.state.get('last_result') or self.state.get('result') or {}
        if result.get('completed') is True or exhausted(result):
            return exhausted(result)
        # Older checkpoints did not retain failed result envelopes. The controller
        # receipt still contains the exact Hermes failure, outside model snapshots.
        role = self.identity.get('role')
        if role in {'researcher', 'reviewer'}:
            paths = sorted((self.task_directory / 'agent-responses' / role).glob('[0-9]*.json'), reverse=True)
            for path in paths:
                result = json.loads(path.read_text())
                if result.get('completed') is True:
                    return False
                if exhausted(result):
                    return True
        return False

    def install(self, agent):
        original_run = agent.run_conversation
        original_tools = agent._execute_tool_calls
        original_persist = agent._persist_session

        def save_recovery(value):
            with self.lock:
                self.state['reasoning_attempts'] = value
                self._save()

        def persist(messages, *args, **kwargs):
            original_persist(messages, *args, **kwargs)
            with self.lock:
                self._save(messages)

        def tools(assistant_message, messages, *args, **kwargs):
            # One durable receipt per tool, including batches originally eligible for parallel execution.
            for call in assistant_message.tool_calls:
                with self.lock:
                    runs = self.task_directory / 'seeded-executions'
                    before = max((int(path.name) for path in runs.glob('*') if path.name.isdigit()), default=0)
                    self.state['pending'] = {'id': call.id, 'execution_before': before}
                    self._save(messages)
                single = copy.copy(assistant_message)
                single.tool_calls = [call]
                original_tools(single, messages, *args, **kwargs)
                with self.lock:
                    self.state.pop('pending', None)
                    self.state['tool_messages'] = history_copy(messages)
                    self._save(messages)

        def run(prompt, **kwargs):
            agent._ar12_checkpoint_replayed = False
            self.turn += 1
            self.path = self.directory / f'turn-{self.turn:04d}.json'
            if self.path.exists():
                self.state = json.loads(self.path.read_text())
                if self.state['state'] == 'complete':
                    agent._ar12_checkpoint_replayed = True
                    return self.state['result']
                self.state['interruptions'] = self.state.get('interruptions', 0) + 1
                history = self._resume_history()
                # A final response persisted just before the result receipt is already usable.
                if (self.state['state'] == 'running' and history and history[-1].get('role') == 'assistant'
                        and not history[-1].get('tool_calls') and history[-1].get('content')):
                    result = {'completed': True, 'failed': False, 'messages': history,
                              'final_response': history[-1]['content']}
                    self.state.update(state='complete', result=result)
                    self._save()
                    agent._ar12_checkpoint_replayed = True
                    return result
                kwargs['conversation_history'] = history
                if 'reasoning_attempts' not in self.state and self._reasoning_exhausted():
                    # Legacy receipts exhausted all native retries before this
                    # counter existed. Do not spend three new max requests.
                    self.state['reasoning_attempts'] = {'max_requests': MAX_REASONING_REQUESTS, 'none_requests': 0}
                    self.state['reasoning_recovery'] = 'none_once_on_resume'
                prompt = ('Continue the same interrupted assignment using the saved conversation and task files. '
                          'Do not restart the hypothesis or repeat completed training/evaluations. '
                          'Inspect receipts for interrupted tools before retrying their effects.')
                if self.state.get('validation_error'):
                    prompt += ' Correct the previous invalid response: ' + self.state['validation_error']
            else:
                self.state = {'state': 'running', 'initial_prompt': prompt,
                              'messages': history_copy(kwargs.get('conversation_history') or []), 'interruptions': 0}
            agent._ar12_reasoning_recovery = ReasoningRecovery(self.state.get('reasoning_attempts'), save=save_recovery)
            self._save()
            result = original_run(prompt, **kwargs)
            # Serialize only the stable conversation contract; provider/client objects are not checkpoints.
            stored = {key: result[key] for key in
                      ('completed', 'failed', 'final_response', 'messages', 'error', 'failure') if key in result}
            if stored.get('messages') is not None:
                stored['messages'] = history_copy(stored['messages'])
            stored = json.loads(json.dumps(stored, default=json_value, ensure_ascii=False, allow_nan=False))
            self.state['last_result'] = stored
            if result.get('completed') and not result.get('failed'):
                self.state.update(state='complete', result=stored)
            else:
                self.state['state'] = 'failed'
            self._save(result.get('messages') or self.state['messages'])
            return result

        def guarded_run(prompt, **kwargs):
            with (self.directory / 'conversation.lock').open('a+b') as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise RuntimeError('Another agent is using this conversation checkpoint') from error
                return run(prompt, **kwargs)

        agent._persist_session = persist
        agent._execute_tool_calls = tools
        agent.run_conversation = guarded_run
        agent._ar12_checkpoint = self
