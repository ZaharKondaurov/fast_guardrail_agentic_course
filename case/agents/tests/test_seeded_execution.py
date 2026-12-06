"""Researchers can execute Python only through their controller-owned seeded tool."""

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from case.agents.seeded_execution import SeededExecution, restrict_execution


def execution(tmp_path, seed=17):
    tmp_path.mkdir(parents=True, exist_ok=True)
    return SeededExecution(tmp_path, seed, python=sys.executable)


def test_independent_task_processes_and_children_get_their_assigned_seed(tmp_path):
    code = ('import json, random, subprocess, sys, os; '
            'child=subprocess.check_output([sys.executable,"-c",'
            '"import random,os;print(os.environ[\\\"AR12_SEED\\\"]);print(random.random())"],text=True); '
            'print(json.dumps([os.environ["AR12_SEED"], random.random(),child,random.Random().random()]))')
    values = []
    for name, seed in [('first', 17), ('repeat', 17), ('other', 18)]:
        result = json.loads(execution(tmp_path / name, seed).handle({'argv': ['-c', code]}))
        assert result['exit_code'] == 0, result
        values.append(json.loads(result['stdout']))
        assert result['seed'] == seed
    assert values[0] == values[1]
    assert values[0] != values[2]
    assert values[0][0] == '17'
    assert values[0][2].splitlines()[0] == '17'


def test_parallel_researchers_do_not_share_environment_or_rng(tmp_path):
    workers = [execution(tmp_path / str(seed), seed) for seed in (17, 18)]
    args = {'argv': ['-c', 'import os,random;print(os.environ["AR12_SEED"]);print(random.random())']}
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda worker: json.loads(worker.handle(args)), workers))
    assert [row['stdout'].splitlines()[0] for row in results] == ['17', '18']
    assert results[0]['stdout'] != results[1]['stdout']


@pytest.mark.parametrize('args', [
    {'argv': ['-I', 'program.py']}, {'argv': ['-S', 'program.py']},
    {'argv': ['-c', 'print(0)'], 'seed': 99}, {'argv': ['-c', 'print(0)'], 'env': {}},
    {'argv': []}, {'argv': 'python program.py'}, {'argv': ['-c', 'print(0)'], 'cwd': '../other'},
])
def test_execution_settings_cannot_be_overridden(tmp_path, args):
    with pytest.raises((ValueError, TypeError)):
        execution(tmp_path).handle(args)
    assert not (tmp_path / 'seeded-executions').exists()


def test_execution_receipt_survives_failure_and_resume(tmp_path):
    worker = execution(tmp_path)
    failed = json.loads(worker.handle({'argv': ['-c', 'raise RuntimeError("expected")']}))
    assert failed['exit_code'] != 0
    assert 'expected' in failed['stderr']
    repeated = json.loads(execution(tmp_path).handle({'argv': ['-c', 'print("ok")']}))
    assert repeated['exit_code'] == 0
    records = sorted((tmp_path / 'seeded-executions').glob('*/record.json'))
    assert len(records) == 2
    assert [json.loads(path.read_text())['seed'] for path in records] == [17, 17]
    assert json.loads(records[0].read_text())['exit_code'] != 0


def test_dispatch_blocks_unadvertised_terminal_and_other_tasks_tools():
    original = Mock()
    agent = SimpleNamespace(_execute_tool_calls=original)
    restrict_execution(agent, 'seeded_python_mine')
    messages = []
    for name in ('terminal', 'execute_code', 'seeded_python_another', 'process'):
        batch = SimpleNamespace(tool_calls=[SimpleNamespace(
            id='call-1', function=SimpleNamespace(name=name))])
        agent._execute_tool_calls(batch, messages, 'task')
    original.assert_not_called()
    assert len(messages) == 4
    assert all('error' in json.loads(row['content']) for row in messages)
    batch = SimpleNamespace(tool_calls=[SimpleNamespace(
        id='call-2', function=SimpleNamespace(name='seeded_python_mine'))])
    agent._execute_tool_calls(batch, messages, 'task')
    original.assert_called_once()


def test_registered_tool_does_not_offer_seed_env_or_interpreter_selection(tmp_path):
    worker = execution(tmp_path)
    registry = Mock()
    assert worker.register(registry) == worker.name
    definition = registry.register.call_args.kwargs
    assert definition['handler'] == worker.handle
    properties = definition['schema']['parameters']['properties']
    assert set(properties) == {'argv', 'cwd', 'timeout_seconds'}
    assert definition['toolset'] == worker.name


def test_python_child_cannot_drop_seed_with_a_clean_environment(tmp_path):
    code = ('import subprocess,sys; print(subprocess.check_output([sys.executable,"-c",'
            '"import os,random;print(os.environ[\\\"AR12_SEED\\\"]);print(random.random())"],'
            'env={"AR12_SEED":"99"},text=True),end="")')
    first = json.loads(execution(tmp_path).handle({'argv': ['-c', code]}))
    assert first['exit_code'] == 0, first
    assert first['stdout'].splitlines()[0] == '17'
    repeated = json.loads(execution(tmp_path).handle({'argv': ['-c', code]}))
    assert repeated['stdout'] == first['stdout']


@pytest.mark.parametrize('flag', ['-I', '-E', '-S', '-IS'])
def test_python_child_cannot_disable_seeded_startup(tmp_path, flag):
    code = f'import subprocess,sys; subprocess.run([sys.executable,{flag!r},"-c","print(0)"])'
    result = json.loads(execution(tmp_path).handle({'argv': ['-c', code]}))
    assert result['exit_code'] != 0
    assert 'cannot use -I, -E or -S' in result['stderr']


def test_nested_launcher_cannot_select_another_seed(tmp_path):
    result = json.loads(execution(tmp_path).handle({'argv': [
        '-m', 'case.agents.reproducibility', '--seed', '99', '--', '-c', 'print("unreachable")',
    ]}))
    assert result['exit_code'] != 0
    assert 'controller owns the task seed' in result['stderr']
    assert result['stdout'] == ''


def test_timeout_terminates_background_training_children(tmp_path):
    code = '''import subprocess,sys,time
from pathlib import Path
subprocess.Popen([sys.executable, '-c',
    'import time;from pathlib import Path;time.sleep(2);Path("survived").write_text("bad")'])
Path('child-started').touch()
time.sleep(20)
'''
    result = json.loads(execution(tmp_path).handle({'argv': ['-c', code], 'timeout_seconds': 1}))
    assert result['state'] == 'timeout'
    assert (tmp_path / 'child-started').exists()
    time.sleep(2.2)
    assert not (tmp_path / 'survived').exists()


def test_missing_interpreter_is_a_saved_failure(tmp_path):
    worker = SeededExecution(tmp_path, 17, python=str(tmp_path / 'missing-python'))
    result = json.loads(worker.handle({'argv': ['-c', 'print(0)']}))
    assert result['state'] == 'failed'
    assert result['exit_code'] is None
    assert 'missing-python' in result['error']
    assert Path(result['receipt']).is_file()


def test_failed_seed_initialization_never_executes_user_code(tmp_path):
    (tmp_path / 'numpy.py').write_text('raise RuntimeError("broken numerical library")')
    root = Path(__file__).resolve().parents[3]
    env = {**os.environ, 'PYTHONPATH': f'{root}:{tmp_path}'}
    result = subprocess.run([sys.executable, '-m', 'case.agents.reproducibility',
                             '--seed', '17', '--', '-c', 'print("must not run")'],
                            env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 78
    assert result.stdout == ''
    assert 'broken numerical library' in result.stderr


def test_training_child_keeps_the_execution_lease_after_controller_death(tmp_path):
    root = Path(__file__).resolve().parents[3]
    program = '''import sys
from pathlib import Path
from case.agents.seeded_execution import SeededExecution
code = 'import os,time;from pathlib import Path;Path("ready").write_text(str(os.getpid()));time.sleep(0.6);Path("finished").touch()'
SeededExecution(Path(sys.argv[1]),17,python=sys.executable).handle({'argv':['-c',code]})
'''
    parent = subprocess.Popen([sys.executable, '-c', program, str(tmp_path)],
                              env={**os.environ, 'PYTHONPATH': str(root)})
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / 'ready').exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (tmp_path / 'ready').exists()
        parent.kill()
        parent.wait()
        execution(tmp_path).wait_for_active()
        assert (tmp_path / 'finished').exists(), 'Resume overlapped a surviving training process'
        record = json.loads(next((tmp_path / 'seeded-executions').glob('*/record.json')).read_text())
        assert record['state'] == 'interrupted' and record['exit_code'] is None
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
        if (tmp_path / 'ready').exists():
            try:
                os.killpg(int((tmp_path / 'ready').read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
