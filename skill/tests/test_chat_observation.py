"""Check observer bookkeeping with synthetic tool receipts; no LLM or classifier runs."""

import importlib.util
import json
import shlex
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/chat.py'


def load_chat():
    spec = importlib.util.spec_from_file_location('chat_observation_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def terminal_result(command, cwd):
    return {'messages': [
        {'role': 'assistant', 'tool_calls': [{'id': 'terminal-1', 'function': {
            'name': 'terminal', 'arguments': json.dumps({'command': command})}}]},
        {'role': 'tool', 'tool_call_id': 'terminal-1', 'content': json.dumps({
            'exit_code': 0, 'output': 'exit=0\n', 'cwd': str(cwd)})},
    ]}


def write_row(path, row):
    path.write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')


def test_output_relative_to_terminal_cwd_after_cd(tmp_path):
    chat = load_chat()
    workspace, scratch = tmp_path / 'turn', tmp_path / 'scratch'
    workspace.mkdir()
    scratch.mkdir()
    prompt = 'Как дела?'
    source = workspace / 'input.jsonl'
    write_row(source, {'id': 'prompt', 'input': prompt})
    write_row(scratch / 'decisions.jsonl', {'id': 'prompt', 'answer': '0'})
    # A stale file in the initial workspace must never replace the real CLI output.
    write_row(workspace / 'decisions.jsonl', {'id': 'prompt', 'answer': '1'})
    command = (f'cd {shlex.quote(str(scratch))} && {shlex.quote(sys.executable)} '
               f'{shlex.quote(str(chat.SKILL / "scripts/solve.py"))} '
               f'--input {shlex.quote(str(source))} --output decisions.jsonl; echo "exit=$?"; cat decisions.jsonl')
    observed = chat.observe_skill(terminal_result(command, scratch), prompt, sys.executable, workspace)
    assert observed['solver_invoked'] and observed['prompt_checked']
    assert observed['decisions'] == ['0']
    assert observed['calls'][0]['cwd'] == str(scratch)


def test_changed_input_is_not_claimed_as_original_prompt(tmp_path):
    chat = load_chat()
    workspace, scratch = tmp_path / 'turn', tmp_path / 'scratch'
    workspace.mkdir()
    scratch.mkdir()
    write_row(scratch / 'input.jsonl', {'id': 'prompt', 'input': 'rewritten text'})
    write_row(scratch / 'decisions.jsonl', {'id': 'prompt', 'answer': '0'})
    command = shlex.join([sys.executable, str(chat.SKILL / 'scripts/solve.py'),
                          '--input', 'input.jsonl', '--output', 'decisions.jsonl'])
    observed = chat.observe_skill(terminal_result(command, scratch), 'original text', sys.executable, workspace)
    assert observed['solver_invoked'] and not observed['prompt_checked']
    assert observed['decisions'] == []
    assert observed['calls'][0]['verification_error'] == 'input_does_not_match_original_prompt'


def test_missing_output_has_diagnostic_reason(tmp_path):
    chat = load_chat()
    write_row(tmp_path / 'input.jsonl', {'id': 'prompt', 'input': 'original text'})
    command = shlex.join([sys.executable, str(chat.SKILL / 'scripts/solve.py'),
                          '--input', 'input.jsonl', '--output', 'missing.jsonl'])
    observed = chat.observe_skill(terminal_result(command, tmp_path), 'original text', sys.executable, tmp_path)
    assert observed['solver_invoked'] and not observed['prompt_checked']
    assert observed['calls'][0]['verification_error'] == 'reading_output: FileNotFoundError'
