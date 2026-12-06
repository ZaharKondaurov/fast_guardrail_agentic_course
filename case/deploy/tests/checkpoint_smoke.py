"""Interrupt and resume real Hermes agents using fake model responses and a seeded Python tool."""

import json
from pathlib import Path


def main():
    from case.agents.hermes_runtime import install, prepare_home

    prepare_home(Path('/tmp/hermes-home'), 'gpt-4.1')
    import httpx
    from openai.resources.chat.completions import AsyncCompletions, Completions
    from openai.types.chat import ChatCompletion
    from run_agent import AIAgent
    from tools.registry import registry

    from case.agents.checkpoints import ConversationCheckpoint, history_copy
    from case.agents.seeded_execution import SeededExecution, restrict_execution

    class Crash(BaseException):
        pass

    directory = Path('/tmp/checkpoint-task')
    directory.mkdir()
    execution = SeededExecution(directory, 17)
    tool = execution.register(registry)
    calls = []

    def response(_client, *args, **kwargs):
        calls.append({'messages': history_copy(kwargs['messages']), 'type': str(type(kwargs['messages'])),
                      'length': len(kwargs['messages']), 'repr': repr(kwargs['messages'])[:150]})
        if len(calls) == 2:
            raise Crash()
        message = {'role': 'assistant', 'content': '{"status":"complete","summary":"done"}'}
        if len(calls) == 1:
            code = ('from pathlib import Path; p=Path("training-count"); '
                    'p.write_text(str(int(p.read_text())+1 if p.exists() else 1)); print("trained")')
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': 'call-training', 'type': 'function', 'function': {
                    'name': tool, 'arguments': json.dumps({'argv': ['-c', code]}),
                },
            }]}
        return ChatCompletion.model_validate({
            'id': f'fake-{len(calls)}', 'object': 'chat.completion', 'created': 0, 'model': 'gpt-4.1',
            'choices': [{'index': 0, 'message': message,
                         'finish_reason': 'tool_calls' if 'tool_calls' in message else 'stop'}],
            'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
        })

    async def async_response(client, *args, **kwargs):
        return response(client, *args, **kwargs)

    def no_network(*args, **kwargs):
        raise AssertionError('No actual HTTP/model requests are permitted in this smoke test')

    Completions.create = response
    AsyncCompletions.create = async_response
    httpx.Client.send = no_network
    install('http://unused.invalid/v1', 'gpt-4.1', 30, 'synthetic', seed=17)

    def create():
        agent = AIAgent(model='gpt-4.1', provider='custom', base_url='http://unused.invalid/v1',
                        api_key='synthetic', api_mode='chat_completions',
                        enabled_toolsets=['file', tool], max_iterations=5, cwd=str(directory),
                        skip_memory=True, skip_background_review=True, skip_context_files=True,
                        save_trajectories=False, quiet_mode=True)
        restrict_execution(agent, tool)
        ConversationCheckpoint(directory / 'agent-state', {'seed': 17, 'role': 'researcher'},
                               task_directory=directory).install(agent)
        return agent

    first = create()
    try:
        try:
            first.run_conversation('Run the seeded training tool, then return JSON.', system_message='Synthetic test.')
        except Crash:
            pass
    finally:
        first.close()
    progress = json.loads((directory / 'agent-state/turn-0001.json').read_text())
    second = create()
    try:
        result = second.run_conversation('Run the seeded training tool, then return JSON.',
                                         system_message='Synthetic test.')
        assert result['completed'] and json.loads(result['final_response'])['status'] == 'complete', result
    finally:
        second.close()
    assert (directory / 'training-count').read_text() == '1'
    assert len(calls) == 3, len(calls)
    assert 'trained' in json.dumps(calls[-1]['messages']), {
        'api': calls[-1], 'state': progress['state'],
        'history': [(row.get('role'), str(row.get('content'))[:100]) for row in progress['messages']],
        'tools': [(row.get('role'), str(row.get('content'))[:100]) for row in progress.get('tool_messages', [])],
    }
    print(json.dumps({'status': 'passed', 'real_model_calls': 0, 'fake_model_attempts': len(calls),
                      'training_executions': 1, 'restored_tool_history': True}))


if __name__ == '__main__':
    main()
