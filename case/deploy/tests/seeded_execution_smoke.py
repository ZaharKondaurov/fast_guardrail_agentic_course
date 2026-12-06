"""Exercise the pinned Hermes registry and seeded ML interpreter without model calls."""

import json
from pathlib import Path


def main():
    from case.agents.hermes_runtime import prepare_home

    prepare_home(Path('/tmp/hermes-home'), 'unused-no-model-calls')
    from model_tools import get_tool_definitions
    from tools.registry import registry

    from case.agents.seeded_execution import FILE_TOOLS, SeededExecution

    directory = Path('/tmp/seeded-researcher')
    directory.mkdir()
    worker = SeededExecution(directory, 17)
    name = worker.register(registry)
    definitions = get_tool_definitions(enabled_toolsets=['file', name], quiet_mode=True)
    tools = {row['function']['name'] for row in definitions}
    assert name in tools, {'selected': sorted(tools), 'registered': registry.get_entry(name)}
    assert tools <= FILE_TOOLS | {name}, tools
    code = ('import json,random,numpy as np,torch,subprocess,sys; '
            'child=subprocess.check_output([sys.executable,"-c",'
            '"import random;print(random.random())"],env={},text=True); '
            'print(json.dumps([random.random(),np.random.default_rng().normal(size=3).tolist(),'
            'torch.rand(3).tolist(),torch.are_deterministic_algorithms_enabled(),child]))')
    first = json.loads(registry.dispatch(name, {'argv': ['-c', code]}))
    second = json.loads(registry.dispatch(name, {'argv': ['-c', code]}))
    assert first['exit_code'] == second['exit_code'] == 0, [first, second]
    assert first['stdout'] == second['stdout'], [first, second]
    assert json.loads(first['stdout'])[3] is True
    assert first['stderr'] == second['stderr'] == '', [first, second]
    print(json.dumps({'status': 'passed', 'model_calls': 0, 'seed': 17,
                      'terminal_available': 'terminal' in tools,
                      'registered_seeded_tool': True, 'repeated_outputs_equal': True,
                      'numpy_torch_and_clean_env_child': True}))


if __name__ == '__main__':
    main()
