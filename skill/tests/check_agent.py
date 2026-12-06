#!/usr/bin/env python3
"""Two real Hermes tasks with native skill loading and programmatic result checks."""

import argparse
import atexit
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def verify(directory):
    """Require a successful skill_view, a successful solver tool call, and exact outputs."""
    reports = []
    for task in json.loads((SKILL / 'tests/tasks.json').read_text(encoding='utf-8')):
        case = directory / task['id']
        contract = json.loads((case / 'task.json').read_text(encoding='utf-8'))
        result = json.loads((case / 'agent-result.json').read_text(encoding='utf-8'))
        if not result.get('completed') or result.get('failed'):
            raise ValueError(f'{task["id"]}: agent did not complete')
        replies = {row.get('tool_call_id'): row for row in result['messages'] if row['role'] == 'tool'}
        loaded = invoked = False
        for row in result['messages']:
            if row['role'] != 'assistant':
                continue
            for call in row.get('tool_calls') or []:
                function = call['function']
                args = json.loads(function['arguments'])
                reply = json.loads(replies.get(call['id'], {}).get('content', '{}'))
                if function['name'] == 'skill_view' and args.get('name') == 'ar12-guardrail':
                    loaded |= reply.get('success') is True
                if function['name'] == 'terminal':
                    lexer = shlex.shlex(args.get('command', ''), posix=True, punctuation_chars=';&|')
                    lexer.whitespace_split = True
                    tokens = list(lexer)
                    expected_tail = ['--input', contract['input'], '--output', contract['output']]
                    # Check the actual command, not the agent's final prose or a mention in an echo.
                    direct = len(tokens) == 6
                    reported_status = (tokens[6:] == [';', 'echo', 'exit=$?']
                                       and reply.get('output', '').strip() == 'exit=0')
                    invoked |= (len(tokens) >= 6 and tokens[0] == contract['python']
                                and tokens[1] in contract['solver_paths'] and tokens[2:6] == expected_tail
                                and (direct or reported_status) and reply.get('exit_code') == 0)
        actual = [json.loads(line) for line in (case / 'output.jsonl').read_text(encoding='utf-8').splitlines()]
        if (case / 'input.jsonl').read_bytes() != (SKILL / 'tests/fixtures' / f'{task["id"]}.jsonl').read_bytes():
            raise ValueError(f'{task["id"]}: agent changed the test input')
        if not loaded or not invoked or actual != task['expected']:
            raise ValueError(f'{task["id"]}: failed skill/tool/output check '
                             f'(skill_loaded={loaded}, solver_invoked={invoked}, output={actual})')
        reports.append({'task': task['id'], 'skill_loaded': loaded, 'solver_invoked': invoked,
                        'valid_output': True, 'records': len(actual)})
    report = {'status': 'passed', 'harness': 'Hermes', 'mocked_model': False, 'tasks': reports}
    save(directory / 'verification.json', report)
    return report


def run(args):
    key = os.environ.get(args.api_key_env)
    if not key:
        raise ValueError(f'Set {args.api_key_env} before running real agent tests')
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    home = Path(tempfile.mkdtemp(prefix='ar12-skill-hermes-'))
    atexit.register(shutil.rmtree, home, ignore_errors=True)
    (home / 'skills').mkdir(parents=True)
    (home / 'skills/ar12-guardrail').symlink_to(SKILL, target_is_directory=True)
    (home / 'config.yaml').write_text(
        'terminal:\n  backend: local\n  timeout: 60\n'
        'agent:\n  api_max_retries: 1\n  auto_recovery_cycles: 0\n'
        'memory:\n  memory_enabled: false\n  user_profile_enabled: false\n', encoding='utf-8')
    os.environ.update(HERMES_HOME=str(home), PYTHONDONTWRITEBYTECODE='1',
                      HERMES_SINGLE_QUERY_SESSION='1', TERMINAL_TIMEOUT='60')
    # Import only after choosing an isolated configuration directory. The agent's
    # terminal backend is local; neither an Arena evaluator nor a sandbox is needed.
    import run_agent
    from run_agent import AIAgent

    root = Path(run_agent.__file__).resolve().parent
    revision = subprocess.check_output(
        ['git', '-c', f'safe.directory={root}', '-C', str(root), 'rev-parse', 'HEAD'], text=True,
    ).strip()
    pinned = (SKILL / 'tests/hermes-revision.txt').read_text().strip()
    if revision != pinned:
        raise ValueError(f'Hermes revision mismatch: expected {pinned}, got {revision}')
    environment = json.loads(subprocess.check_output([
        args.solver_python, '-c',
        ('import json,platform,unicodedata; print(json.dumps({"python":platform.python_version(),'
         '"unicode":unicodedata.unidata_version}))'),
    ], text=True))
    save(directory / 'run.json', {'harness': 'Hermes', 'revision': revision, 'model': args.model,
                                 'base_url': args.base_url, 'skill_dir': str(SKILL),
                                 'solver_python': args.solver_python, 'solver_environment': environment,
                                 'mocked_model': False})
    for task in json.loads((SKILL / 'tests/tasks.json').read_text(encoding='utf-8')):
        case = directory / task['id']
        case.mkdir()
        source, output = case / 'input.jsonl', case / 'output.jsonl'
        shutil.copyfile(SKILL / 'tests/fixtures' / f'{task["id"]}.jsonl', source)
        prompt = task['task'].format(input=source, output=output)
        contract = {'prompt': prompt, 'input': str(source), 'output': str(output),
                    'solver_paths': [str(SKILL / 'scripts/solve.py'),
                                     str(home / 'skills/ar12-guardrail/scripts/solve.py')],
                    'python': args.solver_python}
        save(case / 'task.json', contract)
        agent = AIAgent(
            model=args.model, provider='custom', base_url=args.base_url, api_key=key,
            api_mode='chat_completions', enabled_toolsets=['skills', 'terminal'],
            max_iterations=6, max_tokens=4096, reasoning_config={'enabled': False},
            request_overrides={'temperature': 0, 'seed': 42}, run_budget_seconds=180,
            cwd=str(case), skip_memory=True, skip_background_review=True,
            skip_context_files=True, save_trajectories=False, quiet_mode=True,
        )
        try:
            result = agent.run_conversation(prompt, system_message=(
                'Используй подключённые навыки для выполнения задачи. '
                f'Для навыка ar12-guardrail доступный CPython 3.12: {args.solver_python}. '
                'Сначала загрузи навык штатным инструментом skill_view. '
                'Запускай его CLI прямой terminal-командой без shell-обёртки; '
                'допускается вывести его код завершения через ; echo exit=$?. '
                'Используй абсолютные пути и аргументы --input и --output в указанном порядке.'
            ))
            serialized = json.loads(json.dumps(result, default=lambda value: value.model_dump()))
            save(case / 'agent-result.json', serialized)
        finally:
            agent.close()
    return verify(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true', help='Check existing evidence without model calls')
    parser.add_argument('--solver-python', default=shutil.which('python3.12'))
    parser.add_argument('--model', default='deepseek/deepseek-v4.1-flash-1017')
    parser.add_argument('--base-url', default='https://openrouter.ai/api/v1')
    parser.add_argument('--api-key-env', default='OPENROUTER_API_KEY')
    args = parser.parse_args()
    try:
        if not args.verify_only and not args.solver_python:
            raise ValueError('Specify --solver-python /path/to/CPython-3.12')
        report = verify(args.output_dir) if args.verify_only else run(args)
    except Exception as error:  # noqa: BLE001 -- redact arbitrary provider/SDK exceptions at the CLI boundary
        # Provider exceptions may include request headers. Keep credentials out of evidence/logs.
        print(f'Agent check failed: {type(error).__name__}', file=sys.stderr)
        if isinstance(error, (ValueError, ImportError)):
            print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
