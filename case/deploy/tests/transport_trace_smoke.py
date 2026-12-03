"""Exercise trace attribution through the actual sync/async SDK in the pinned Hermes image."""

import asyncio
import json
from pathlib import Path


def main():
    from case.agents.hermes_runtime import install, prepare_home
    from case.agents.usage import agent_label

    prepare_home(Path('/tmp/hermes-home'), 'synthetic-model')
    import httpx
    import openai

    captured = []

    def response(request):
        captured.append({'body': json.loads(request.content), 'headers': dict(request.headers)})
        return httpx.Response(200, request=request, json={
            'id': f'synthetic-{len(captured)}', 'object': 'chat.completion', 'created': 0,
            'model': 'synthetic-model', 'choices': [{'index': 0, 'finish_reason': 'length',
                'message': {'role': 'assistant', 'content': '', 'reasoning': 'raw reasoning'}}],
            'usage': {'prompt_tokens': 3, 'completion_tokens': 4, 'total_tokens': 7},
        })

    def sync_send(client, request, **kwargs):
        return response(request)

    async def async_send(client, request, **kwargs):
        return response(request)

    # No network is used, including calls originating in SDK internals.
    httpx.Client.send = sync_send
    httpx.AsyncClient.send = async_send
    state = install('http://unused.invalid/v1', 'synthetic-model', 30,
                    seed=42, trace_run_id='synthetic-run')
    token = agent_label.set(('reviewer', 'boosting'))
    try:
        with openai.OpenAI() as client:
            result = client.chat.completions.create(model='synthetic-model',
                messages=[{'role': 'user', 'content': 'test'}], max_tokens=64)
            assert result.choices[0].finish_reason == 'length'
    finally:
        agent_label.reset(token)

    async def call():
        token = agent_label.set(('researcher', 'variant'))
        try:
            async with openai.AsyncOpenAI() as client:
                result = await client.chat.completions.create(model='synthetic-model',
                    messages=[{'role': 'user', 'content': 'test'}], max_completion_tokens=128)
                assert result.choices[0].finish_reason == 'length'
        finally:
            agent_label.reset(token)

    asyncio.run(call())
    assert not state.failed.is_set() and len(captured) == 2
    for row, role, task in zip(captured, ['reviewer', 'researcher'], ['boosting', 'variant'], strict=True):
        assert row['headers']['x-ar12-agent-role'] == role
        assert row['headers']['x-ar12-agent-task'] == task
        assert row['headers']['x-ar12-agent-run'] == 'synthetic-run'
        assert (row['body']['seed'], row['body']['temperature'], row['body']['top_p']) == (42, 0, 1)
        assert 'extra_headers' not in row['body']
    assert captured[0]['body']['max_tokens'] == 64
    assert captured[1]['body']['max_completion_tokens'] == 128
    print(json.dumps({'status': 'passed', 'sync_and_async_attribution': True,
                      'output_budgets_preserved': True, 'real_model_calls': 0}))


if __name__ == '__main__':
    main()
