"""Real Hermes must use max/max/max/none, with synthetic SDK replies and no network."""

import asyncio
import json
from pathlib import Path


def main():
    from case.agents.checkpoint_io import save
    from case.agents.checkpoints import ConversationCheckpoint
    from case.agents.hermes_runtime import PRIMARY_REQUEST_FLAG, install, prepare_home
    from case.agents.reasoning_recovery import ReasoningRecovery, active_recovery

    model = 'deepseek/deepseek-v4.1-flash-1017'
    prepare_home(Path('/tmp/hermes-home'), model)
    import httpx
    import openai
    from openai.resources.chat.completions import AsyncCompletions, Completions
    from openai.types.chat import ChatCompletion
    from run_agent import AIAgent

    calls = []
    mode = {'success_on': 4, 'count': 0, 'tool_on': [], 'aux_on': 0}
    auxiliary = []
    evidence = Path('/tmp/reasoning-evidence.txt')
    evidence.write_text('Saved evidence for a synthetic read-only tool call.\n')

    def response(client, *args, **kwargs):
        assert PRIMARY_REQUEST_FLAG not in kwargs  # Local routing marker never reaches the SDK/upstream.
        if kwargs.get('messages') == [{'role': 'user', 'content': 'synthetic compression'}]:
            auxiliary.append(kwargs.get('reasoning_effort'))
            return ChatCompletion.model_validate({
                'id': 'fake-summary', 'object': 'chat.completion', 'created': 0, 'model': model,
                'choices': [{'index': 0, 'finish_reason': 'stop',
                             'message': {'role': 'assistant', 'content': 'Context summary.'}}],
            })
        mode['count'] += 1
        calls.append({'effort': kwargs.get('reasoning_effort'), 'max_tokens': kwargs.get('max_tokens')})
        if mode['count'] == mode['aux_on']:
            with openai.OpenAI() as helper:
                helper.chat.completions.create(model=model,
                    messages=[{'role': 'user', 'content': 'synthetic compression'}])
        recovered = mode['count'] == mode['success_on']
        tool = mode['count'] in mode['tool_on']
        return ChatCompletion.model_validate({
            'id': f'synthetic-{len(calls)}', 'object': 'chat.completion', 'created': 0, 'model': model,
            'choices': [{'index': 0, 'finish_reason': 'stop' if recovered else 'tool_calls' if tool else 'length', 'message': {
                'role': 'assistant', 'content': '{"verdict":"approve","summary":"done"}' if recovered else '',
                'reasoning': None if recovered else 'synthetic reasoning consumed the budget',
                'tool_calls': [{'id': f'read-{len(calls)}', 'type': 'function', 'function': {
                    'name': 'read_file', 'arguments': json.dumps({'path': str(evidence)}),
                }}] if tool else None,
            }}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 16, 'total_tokens': 26,
                          'completion_tokens_details': {'reasoning_tokens': 0 if recovered else 16}},
        })

    def no_network(*args, **kwargs):
        raise AssertionError('No actual HTTP/model requests are permitted')

    async def async_response(client, *args, **kwargs):
        return response(client, *args, **kwargs)

    Completions.create = response
    AsyncCompletions.create = async_response
    httpx.Client.send = no_network
    httpx.AsyncClient.send = no_network
    install('http://unused.invalid/v1', model, 30, 'synthetic', seed=42)
    def create():
        return AIAgent(model=model, provider='custom', base_url='http://unused.invalid/v1', api_key='synthetic',
                    api_mode='chat_completions', reasoning_config={'enabled': True, 'effort': 'max'},
                    enabled_toolsets=['file'], max_iterations=20, cwd='/tmp', skip_memory=True,
                    skip_background_review=True, skip_context_files=True, save_trajectories=False, quiet_mode=True)
    agent = create()
    try:
        result = agent.run_conversation('Return the review JSON.', system_message='Synthetic review.')
    finally:
        agent.close()
    assert result.get('completed') and not result.get('failed'), result
    assert json.loads(result['final_response'])['verdict'] == 'approve'
    assert len(calls) == 4 and [call['effort'] for call in calls] == ['max', 'max', 'max', 'none'], calls
    first_sequence = [call['effort'] for call in calls]
    for success_on in [1, 2, 3, 0]:
        mode.update(success_on=success_on, count=0)
        start = len(calls)
        agent = create()
        try:
            result = agent.run_conversation('Return the review JSON.', system_message='Synthetic review.')
        finally:
            agent.close()
        assert bool(result.get('completed')) == bool(success_on), result
        expected = ['max'] * success_on if success_on else ['max', 'max', 'max', 'none']
        assert [call['effort'] for call in calls[start:]] == expected, calls[start:]

    for tools, auxiliary_on, success_on in [([2], 0, 6), ([2, 4], 0, 8), ([], 2, 4)]:
        mode.update(success_on=success_on, count=0, tool_on=tools, aux_on=auxiliary_on)
        start = len(calls)
        agent = create()
        try:
            result = agent.run_conversation('Return review JSON; read evidence if necessary.',
                                            system_message='Synthetic review.')
        finally:
            agent.close()
        assert result.get('completed'), result
        assert [call['effort'] for call in calls[start:]] == ['max'] * (success_on - 1) + ['none'], calls[start:]
    assert auxiliary == ['max'], auxiliary

    mode.update(success_on=1, count=0, tool_on=[], aux_on=0)
    directory = Path('/tmp/reasoning-resume')
    directory.mkdir()
    checkpoint = ConversationCheckpoint(directory / 'state', {'role': 'reviewer', 'seed': 42},
                                        task_directory=directory)
    save(directory / 'state/turn-0001.json', {
        'state': 'failed', 'messages': [{'role': 'user', 'content': 'Return the review JSON.'}],
        'interruptions': 0, 'last_result': {'completed': False, 'final_response': (
            'No visible answer was produced: reasoning consumed the entire budget each time.')},
    })
    resumed = create()
    checkpoint.install(resumed)
    try:
        result = resumed.run_conversation('Return the same review JSON.', system_message='Synthetic review.')
    finally:
        resumed.close()
    assert result.get('completed') and json.loads(result['final_response'])['verdict'] == 'approve'
    assert mode['count'] == 1 and calls[-1]['effort'] == 'none', calls
    for max_requests in [1, 2, 3]:
        directory = Path(f'/tmp/reasoning-resume-{max_requests}')
        directory.mkdir()
        checkpoint = ConversationCheckpoint(directory / 'state', {'role': 'reviewer', 'seed': 42},
                                            task_directory=directory)
        save(directory / 'state/turn-0001.json', {
            'state': 'running', 'messages': [{'role': 'user', 'content': 'Return the review JSON.'}],
            'interruptions': 0, 'reasoning_attempts': {'max_requests': max_requests, 'none_requests': 0},
        })
        mode.update(success_on=4 - max_requests, count=0)
        start = len(calls)
        resumed = create()
        checkpoint.install(resumed)
        try:
            result = resumed.run_conversation('Return the same review JSON.', system_message='Synthetic review.')
        finally:
            resumed.close()
        assert result.get('completed'), result
        assert [call['effort'] for call in calls[start:]] == ['max'] * (3 - max_requests) + ['none']
        assert checkpoint.state['reasoning_attempts'] == {'max_requests': 0, 'none_requests': 0}

    async def async_attempts():
        mode.update(success_on=4, count=0)
        start = len(calls)
        recovery = ReasoningRecovery()
        token = active_recovery.set(recovery)
        try:
            async with openai.AsyncOpenAI() as client:
                for _ in range(4):
                    await client.chat.completions.create(model=model,
                        messages=[{'role': 'user', 'content': 'test'}], reasoning_effort='none',
                        **{PRIMARY_REQUEST_FLAG: True})
        finally:
            active_recovery.reset(token)
        assert [call['effort'] for call in calls[start:]] == first_sequence
        assert recovery.state == {'max_requests': 0, 'none_requests': 0}

    asyncio.run(async_attempts())
    print(json.dumps({'status': 'passed', 'real_model_calls': 0, 'fake_model_attempts': len(calls),
                      'effort_sequence': first_sequence, 'visible_answer_recovered': True,
                      'early_success_and_none_exhaustion_checked': True, 'resume_preserves_allowance': True,
                      'async_sdk_policy_checked': True, 'tool_call_resets_hermes_ceiling': True,
                      'compression_does_not_reset_retry_budget': True}))


if __name__ == '__main__':
    main()
