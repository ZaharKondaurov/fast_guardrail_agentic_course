"""Real Hermes finalization appends a file advisory; controller keeps model JSON and the warning."""

import json
from pathlib import Path


def main():
    from case.agents.hermes_runtime import install, prepare_home

    prepare_home(Path('/tmp/hermes-home'), 'gpt-4.1')
    import httpx
    from openai.resources.chat.completions import Completions
    from openai.types.chat import ChatCompletion
    from run_agent import AIAgent

    from case.agents.round_runtime import CampaignRounds

    original = '{"status":"complete","summary":"Synthetic package already trained"}'
    advisory = 'File mutation warning: synthetic verification script was not overwritten.'
    active = {}
    calls = []

    def response(client, *args, **kwargs):
        calls.append(kwargs)
        # The actual Hermes finalizer reads this tracker after the model answers.
        active['agent']._turn_failed_file_mutations = {'synthetic.py': {'error': 'not overwritten'}}
        return ChatCompletion.model_validate({
            'id': 'synthetic', 'object': 'chat.completion', 'created': 0, 'model': 'gpt-4.1',
            'choices': [{'index': 0, 'finish_reason': 'stop',
                         'message': {'role': 'assistant', 'content': original}}],
            'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
        })

    def no_network(*args, **kwargs):
        raise AssertionError('No actual HTTP/model requests are permitted')

    Completions.create = response
    httpx.Client.send = no_network
    install('http://unused.invalid/v1', 'gpt-4.1', 30, 'synthetic', seed=17)
    directory = Path('/tmp/agent-json-task')
    directory.mkdir()

    def factory(**kwargs):
        agent = AIAgent(model='gpt-4.1', provider='custom', base_url='http://unused.invalid/v1',
                        api_key='synthetic', api_mode='chat_completions', enabled_toolsets=['file'],
                        max_iterations=3, cwd=str(directory), skip_memory=True, skip_background_review=True,
                        skip_context_files=True, save_trajectories=False, quiet_mode=True)
        agent._ar12_seeded_tool = 'seeded_python_synthetic'
        agent._file_mutation_verifier_enabled = lambda: True
        agent._file_mutations_still_failed = lambda failed: failed
        agent._format_file_mutation_failure_footer = lambda failed: advisory
        active['agent'] = agent
        return agent

    runtime = CampaignRounds(campaign=directory, journal=None, config={'seed': 17}, factory=factory,
                             model='gpt-4.1', prompt='synthetic', train_url=None, public_url='http://unused.invalid')
    parsed = runtime._agent('researcher', 'synthetic', directory, 'Return the requested JSON.')
    saved = json.loads((directory / 'agent-responses/researcher/000001.json').read_text())
    assert saved['last_message']['content'] == original
    assert saved['final_response'] == original + '\n\n' + advisory, saved
    assert parsed['status'] == 'complete' and parsed['framework_notices'] == [advisory]
    assert advisory in parsed['summary'] and len(calls) == 1
    print(json.dumps({'status': 'passed', 'real_hermes_footer': True, 'advisory_preserved': True,
                      'model_calls': 0, 'fake_model_attempts': len(calls)}))


if __name__ == '__main__':
    main()
