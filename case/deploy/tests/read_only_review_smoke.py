"""Real Hermes reviewer can read files but cannot execute or write, using fake SDK replies."""

import json
from pathlib import Path


def main():
    from case.agents.checkpoints import ConversationCheckpoint
    from case.agents.hermes_runtime import install, prepare_home
    from case.agents.review_access import READ_TOOLS, restrict_review

    model = 'synthetic-model'
    prepare_home(Path('/tmp/hermes-home'), model)
    import httpx
    from openai.resources.chat.completions import Completions
    from openai.types.chat import ChatCompletion
    from run_agent import AIAgent

    directory = Path('/tmp/review')
    snapshot = directory / 'snapshot'
    snapshot.mkdir(parents=True)
    source = snapshot / 'solve.py'
    source.write_text('from pathlib import Path\nPath("/tmp/executed").touch()\nVALUE = 42\n')
    before = source.read_bytes()
    requests = []

    def call(name, arguments, identifier):
        return {'id': identifier, 'type': 'function',
                'function': {'name': name, 'arguments': json.dumps(arguments)}}

    def response(client, *args, **kwargs):
        assert {tool['function']['name'] for tool in kwargs['tools']} == READ_TOOLS
        requests.append(kwargs)
        if len(requests) == 1:
            tools = [call('terminal', {'command': 'touch /tmp/executed'}, 'execute'),
                     call('write_file', {'path': str(source), 'content': 'changed'}, 'write')]
        elif len(requests) == 2:
            replies = [row for row in kwargs['messages'] if row['role'] == 'tool']
            assert len(replies) == 2 and all(
                'read-only' in row['content'] or 'does not exist' in row['content'] for row in replies), replies
            tools = [call('read_file', {'path': str(source)}, 'read')]
        else:
            assert len(requests) == 3
            replies = [row for row in kwargs['messages'] if row['role'] == 'tool']
            assert any(row.get('tool_call_id') == 'read' and 'VALUE = 42' in row['content'] for row in replies)
            tools = []
        return ChatCompletion.model_validate({
            'id': f'fake-{len(requests)}', 'object': 'chat.completion', 'created': 0, 'model': model,
            'choices': [{'index': 0, 'finish_reason': 'tool_calls' if tools else 'stop',
                         'message': {'role': 'assistant', 'content': None if tools else
                                     '{"verdict":"approve","summary":"Read source and saved evidence."}',
                                     'tool_calls': tools or None}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 10, 'total_tokens': 20},
        })

    def no_network(*args, **kwargs):
        raise AssertionError('No real HTTP/model calls are permitted')

    Completions.create = response
    httpx.Client.send = no_network
    install('http://unused.invalid/v1', model, 30, 'synthetic')
    agent = AIAgent(model=model, provider='custom', base_url='http://unused.invalid/v1', api_key='synthetic',
                    api_mode='chat_completions', reasoning_config={'enabled': True, 'effort': 'max'},
                    enabled_toolsets=['file'], max_iterations=8, cwd=str(directory), skip_memory=True,
                    skip_background_review=True, skip_context_files=True, save_trajectories=False, quiet_mode=True)
    restrict_review(agent)
    checkpoint = ConversationCheckpoint(directory / 'state', {'role': 'reviewer', 'seed': 42},
                                        task_directory=directory)
    checkpoint.install(agent)
    try:
        result = agent.run_conversation('Read the snapshot and return review JSON.',
                                        system_message='This is a read-only review.')
    finally:
        agent.close()
    assert result.get('completed') and json.loads(result['final_response'])['verdict'] == 'approve', result
    assert source.read_bytes() == before and not Path('/tmp/executed').exists()
    assert not list(snapshot.glob('__pycache__/*'))
    print(json.dumps({'status': 'passed', 'real_model_calls': 0, 'only_read_tools_advertised': True,
                      'execution_and_writes_blocked': True, 'checkpoint_dispatch_checked': True,
                      'snapshot_unchanged': True}))


if __name__ == '__main__':
    main()
