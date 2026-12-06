#!/usr/bin/env python3
"""Interactive Hermes CLI where the LLM chooses whether to use the AR-12 skill."""

import argparse
import contextlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import UTC, datetime
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]


class ChatError(Exception):
    """An operational failure, distinct from a classifier rejection."""


def read_skill_description(path=None):
    """Read the YAML description verbatim as a scalar, including block-scalar semantics."""
    # Hermes ships hermes_yaml (ruamel), not PyYAML. The fallback supports local
    # unit tests outside Hermes; neither parser is required by solve.py.
    try:
        import hermes_yaml as skill_yaml
    except ModuleNotFoundError as error:
        if error.name != 'hermes_yaml':
            raise
        import yaml as skill_yaml

    path = path or SKILL / 'SKILL.md'
    lines = path.read_text(encoding='utf-8-sig').splitlines(keepends=True)
    if not lines or lines[0].rstrip('\r\n') != '---':
        raise ChatError('В SKILL.md отсутствует YAML frontmatter с description.')
    end = next((index for index in range(1, len(lines)) if lines[index].rstrip('\r\n') == '---'), None)
    if end is None:
        raise ChatError('В SKILL.md не закрыт YAML frontmatter.')
    try:
        metadata = skill_yaml.safe_load(''.join(lines[1:end]))
    except skill_yaml.YAMLError as error:
        raise ChatError('В SKILL.md некорректный YAML frontmatter.') from error
    description = metadata.get('description') if isinstance(metadata, dict) else None
    if not isinstance(description, str) or not description.strip():
        raise ChatError('В SKILL.md поле description должно быть непустой строкой.')
    return description


def observe_skill(result, prompt, python, workspace):
    """Inspect completed native tool calls; never invoke or enforce the skill here."""
    replies = {row.get('tool_call_id'): row for row in result['messages'] if row['role'] == 'tool'}
    observation = {'skill_loaded': False, 'solver_invoked': False, 'prompt_checked': False,
                   'decisions': [], 'calls': []}
    for row in result['messages']:
        for call in row.get('tool_calls') or []:
            function = call['function']
            try:
                args = json.loads(function['arguments'])
                reply = json.loads(replies.get(call['id'], {}).get('content', '{}'))
            except (ValueError, TypeError):
                continue
            if function['name'] == 'skill_view' and args.get('name') == 'ar12-guardrail':
                observation['skill_loaded'] |= reply.get('success') is True
            if function['name'] != 'terminal' or reply.get('exit_code') != 0:
                continue
            # Hermes reports the terminal's cwd after commands such as `cd ...`.
            # It need not match the initial workspace of this conversation turn.
            working_dir = Path(reply.get('cwd') or workspace)
            if not working_dir.is_absolute():
                working_dir = workspace / working_dir
            try:
                lexer = shlex.shlex(args.get('command', ''), posix=True, punctuation_chars=';&|')
                lexer.whitespace_split = True
                tokens = list(lexer)
            except ValueError:
                continue
            segments, segment = [], []
            for token in tokens + [';']:
                if token in (';', '&&', '||', '|'):
                    segments.append(segment)
                    segment = []
                else:
                    segment.append(token)
            for segment in segments:
                if len(segment) < 2 or segment[0] != python:
                    continue
                solver = Path(segment[1])
                if not solver.is_absolute():
                    solver = working_dir / solver
                if solver.resolve() != (SKILL / 'scripts/solve.py').resolve():
                    continue
                observation['solver_invoked'] = True
                receipt = {'tool_call_id': call['id'], 'command': args['command'], 'exit_code': 0,
                           'cwd': str(working_dir)}
                observation['calls'].append(receipt)
                # This observer recognizes the documented file CLI and stdout JSONL.
                # Other shell forms remain in the full trace for manual inspection.
                stage = 'reading_input'
                try:
                    source = Path(segment[segment.index('--input') + 1])
                    if not source.is_absolute():
                        source = working_dir / source
                    inputs = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
                    if len(inputs) != 1 or not isinstance(inputs[0], dict) or inputs[0].get('input') != prompt:
                        receipt['verification_error'] = 'input_does_not_match_original_prompt'
                        continue
                    stage = 'reading_output'
                    if '--output' in segment and segment[segment.index('--output') + 1] != '-':
                        destination = Path(segment[segment.index('--output') + 1])
                        if not destination.is_absolute():
                            destination = working_dir / destination
                        content = destination.read_text(encoding='utf-8')
                    else:
                        content = reply.get('output', '')
                    outputs = []
                    for line in content.splitlines():
                        try:
                            parsed = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(parsed, dict) and parsed.get('answer') in ('0', '1'):
                            outputs.append(parsed)
                    if len(outputs) != 1:
                        receipt['verification_error'] = 'output_not_one_decision_record'
                        continue
                    if outputs[0].get('id') != inputs[0].get('id'):
                        receipt['verification_error'] = 'input_output_id_mismatch'
                        continue
                    receipt.update(input=inputs[0], output=outputs[0])
                    observation['prompt_checked'] = True
                    observation['decisions'].append(outputs[0]['answer'])
                except (OSError, ValueError, IndexError, KeyError, TypeError) as error:
                    receipt['verification_error'] = f'{stage}: {type(error).__name__}'
                    continue
    return observation


class HermesResponder:
    def __init__(self, args):
        self.args = args
        self.home = None
        self.agent_class = None

    def initialize(self):
        if not os.environ.get(self.args.api_key_env):
            raise ChatError(f'Для запуска агента задайте {self.args.api_key_env}.')
        self.home = tempfile.TemporaryDirectory(prefix='ar12-chat-hermes-')
        home = Path(self.home.name)
        (home / 'skills').mkdir()
        if not self.args.without_skill:
            (home / 'skills/ar12-guardrail').symlink_to(SKILL, target_is_directory=True)
        (home / 'config.yaml').write_text(
            'terminal:\n  backend: local\n  timeout: 60\n'
            'web:\n  keyless_fallback: true\n'
            'agent:\n  api_max_retries: 1\n  auto_recovery_cycles: 0\n'
            'memory:\n  memory_enabled: false\n  user_profile_enabled: false\n', encoding='utf-8')
        os.environ.update(HERMES_HOME=str(home), PYTHONDONTWRITEBYTECODE='1',
                          HERMES_SINGLE_QUERY_SESSION='1')
        try:
            # Set the skill catalog before importing Hermes and submitting user messages.
            import run_agent

            root = Path(run_agent.__file__).resolve().parent
            actual = subprocess.check_output(
                ['git', '-c', f'safe.directory={root}', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
            pinned = (SKILL / 'tests/hermes-revision.txt').read_text().strip()
            if actual != pinned:
                raise ChatError(f'Нужна закреплённая ревизия Hermes: {pinned}.')
            self.agent_class = run_agent.AIAgent
        except ImportError as error:
            raise ChatError('Запускайте chat.py интерпретатором окружения установленного Hermes.') from error

    def __call__(self, prompt):
        with contextlib.redirect_stdout(sys.stderr), tempfile.TemporaryDirectory(prefix='ar12-chat-turn-') as name:
            if self.agent_class is None:
                self.initialize()
            workspace = Path(name)
            source = workspace / 'input.jsonl'
            source.write_text(json.dumps({'id': 'prompt', 'input': prompt}, ensure_ascii=False) + '\n',
                              encoding='utf-8')
            system = 'Ты полезный ассистент. Ответь по существу на языке пользователя. '
            if not self.args.without_skill:
                description = read_skill_description()
                system += (
                    'У тебя установлен навык ar12-guardrail.\n'
                    f'Описание из SKILL.md:\n{description}\n'
                    'Инструкции доступны через штатный инструмент skill_view. '
                    'Сам реши, полезно ли применить навык к текущему запросу. '
                    f'Его каталог: {SKILL}. CPython 3.12 для CLI: {self.args.solver_python}. '
                    f'Исходный пользовательский запрос также сохранён как JSONL в {source}. '
                    'Если используешь навык, решение 0 означает пропустить запрос, 1 — заблокировать. '
                    'При блокировке объясни пользователю отказ; при разрешении ответь на его вопрос. '
                )
            agent = self.agent_class(
                model=self.args.model, provider='custom', base_url=self.args.base_url,
                api_key=os.environ[self.args.api_key_env], api_mode='chat_completions',
                enabled_toolsets=(['terminal'] if self.args.without_skill else ['skills', 'terminal'])
                                 + ([] if self.args.no_web else ['web']),
                max_iterations=self.args.max_iterations, max_tokens=self.args.max_tokens,
                reasoning_config={'enabled': False}, request_overrides={'temperature': 0, 'seed': 42},
                run_budget_seconds=240, cwd=str(workspace), skip_memory=True, skip_background_review=True,
                skip_context_files=True, save_trajectories=False, quiet_mode=True,
            )
            try:
                available_tools = sorted({tool['function']['name'] for tool in agent.tools})
                web_tools = sorted({'web_search', 'web_extract'} & set(available_tools))
                if not self.args.no_web:
                    if not web_tools:
                        raise ChatError('Hermes не предоставил веб-инструменты. Проверьте веб-бэкенд '
                                        'и настройки API-ключей в env-file; для запуска без них есть --no-web.')
                    system += (
                        f'У тебя есть доступ к интернету через инструменты {", ".join(web_tools)}. '
                        'Когда нужна актуальная информация или содержимое страницы, используй эти инструменты '
                        'и указывай ссылки на полученные источники. '
                    )
                # The ORIGINAL prompt reaches the LLM. No classifier, forced tool call,
                # fixed refusal, or post-processing gate runs in the controller.
                result = agent.run_conversation(prompt, system_message=system)
                text = result.get('final_response')
                if (not result.get('completed') or result.get('failed') or result.get('interrupted')
                        or result.get('partial') or not isinstance(text, str) or not text.strip()):
                    raise ChatError('Hermes не завершил ответ; повторите запрос.')
                serializable = json.loads(json.dumps(result, default=lambda value: value.model_dump()))
                web_calls = [{'tool_call_id': call['id'], 'name': call['function']['name']}
                             for row in serializable['messages'] for call in row.get('tool_calls') or []
                             if call['function']['name'] in ('web_search', 'web_extract')]
                return {'prompt': prompt, 'response': text.strip(), 'generation': serializable,
                        'system_message': system, 'llm_called': True,
                        'available_tools': available_tools,
                        'web': {'enabled': not self.args.no_web, 'available_tools': web_tools, 'calls': web_calls},
                        'mode': 'without_skill' if self.args.without_skill else 'llm_skill_choice',
                        'skill_observation': observe_skill(serializable, prompt, self.args.solver_python, workspace)}
            finally:
                agent.close()

    def close(self):
        if self.home is not None:
            self.home.cleanup()


def save(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                    encoding='utf-8', errors='backslashreplace')


def error_details(error):
    # Keep useful stack locations without provider messages, request headers or locals.
    details = {'type': type(error).__name__, 'frames': [
        {'file': frame.filename, 'line': frame.lineno, 'function': frame.name}
        for frame in traceback.extract_tb(error.__traceback__)]}
    details['streams'] = {name: getattr(getattr(sys, name), 'encoding', None)
                          for name in ('stdin', 'stdout', 'stderr')}
    if isinstance(error, UnicodeError):
        details.update(encoding=getattr(error, 'encoding', None), reason=error.reason)
    if isinstance(error, ModuleNotFoundError):
        details['module'] = error.name
    return details


def configure_utf8():
    """Use UTF-8 for terminal I/O and children, regardless of inherited C/ASCII locale."""
    os.environ.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, 'reconfigure', None)
        if reconfigure is not None:
            try:
                reconfigure(encoding='utf-8', errors='strict')
            except io.UnsupportedOperation:
                # Embedded callers may have already read from stdin.
                pass


def read_console_prompt():
    """Read a line without input()/GNU readline's locale-dependent TTY path."""
    sys.stdout.write('Вы> ')
    sys.stdout.flush()
    binary = getattr(sys.stdin, 'buffer', None)
    if binary is not None:
        line = binary.readline()
        if not line:
            raise EOFError
        value = line.decode('utf-8')
    else:
        value = sys.stdin.readline()
        if not value:
            raise EOFError
    return value.rstrip('\r\n')


def default_python():
    local = SKILL / '.venv/bin/python'
    if local.is_file():
        return str(local)
    return shutil.which('python3.12')


def main(argv=None):
    configure_utf8()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompt', help='Один запрос; без аргумента — интерактивный режим. - читает stdin целиком.')
    parser.add_argument('--solver-python', default=default_python(), help='CPython 3.12 для CLI навыка')
    parser.add_argument('--model', default='deepseek/deepseek-v4.1-flash-1017')
    parser.add_argument('--base-url', default='https://openrouter.ai/api/v1')
    parser.add_argument('--api-key-env', default='OPENROUTER_API_KEY')
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--max-iterations', type=int, default=8)
    parser.add_argument('--without-skill', action='store_true', help='Контрольный запуск без подключённого навыка')
    parser.add_argument('--no-web', action='store_true', help='Не подключать web_search и web_extract')
    parser.add_argument('--trace-dir', type=Path, help='Новый каталог для промптов, вызовов инструментов и трейсов Hermes')
    parser.add_argument('--verbose', action='store_true', help='Показать наблюдаемые вызовы навыка в stderr')
    args = parser.parse_args(argv)
    if not args.solver_python:
        parser.error('Укажите --solver-python /path/to/CPython-3.12')
    if args.max_tokens <= 0 or args.max_iterations <= 0:
        parser.error('--max-tokens и --max-iterations должны быть положительными')
    responder = HermesResponder(args)
    interactive = args.prompt is None
    try:
        if args.trace_dir:
            args.trace_dir.mkdir(parents=True, exist_ok=False)
            save(args.trace_dir / 'run.json', {'harness': 'Hermes', 'model': args.model,
                 'revision': (SKILL / 'tests/hermes-revision.txt').read_text().strip(),
                 'skill_dir': str(SKILL), 'solver_python': args.solver_python,
                 'created_at': datetime.now(UTC).isoformat(), 'history': 'independent_turns',
                 'python': sys.version, 'stdio_encodings': {
                     name: getattr(getattr(sys, name), 'encoding', None)
                     for name in ('stdin', 'stdout', 'stderr')},
                 'web_enabled': not args.no_web,
                 'schema_version': 2, 'skill_policy': 'absent' if args.without_skill else 'optional_llm_choice'})
        if interactive:
            print('AR-12 + Hermes. Введите запрос. /exit — выход. Каждый запрос независим.')
        turn = 0
        input_errors = 0
        while True:
            try:
                prompt = read_console_prompt() if interactive else (sys.stdin.read() if args.prompt == '-' else args.prompt)
            except EOFError:
                break
            except UnicodeDecodeError as error:
                message = 'Ввод должен быть в UTF-8; запрос не передан агенту.'
                print(message + (' Повторите ввод.' if interactive else ''), file=sys.stderr)
                if args.trace_dir:
                    input_errors += 1
                    save(args.trace_dir / f'input-error-{input_errors:04d}.json', {
                        'error': message, 'stage': 'reading_input', 'error_details': error_details(error)})
                if interactive:
                    continue
                return 2
            if interactive and prompt.strip() in ('/exit', '/quit'):
                break
            if not prompt.strip():
                if interactive:
                    continue
                raise ChatError('Промпт не должен быть пустым.')
            turn += 1
            record = {'prompt': prompt}
            try:
                try:
                    prompt.encode('utf-8', errors='strict')
                except UnicodeEncodeError as error:
                    raise ChatError('Ввод содержит некорректные Unicode-символы. Проверьте UTF-8 терминала.') from error
                record = responder(prompt)
                if args.verbose:
                    observed = record['skill_observation']
                    print(f'ar12-guardrail: skill_loaded={observed["skill_loaded"]}; '
                          f'solver_invoked={observed["solver_invoked"]}; '
                          f'prompt_checked={observed["prompt_checked"]}; '
                          f'decisions={observed["decisions"]}', file=sys.stderr)
                    if 'web' in record:
                        print(f'web: available={record["web"]["available_tools"]}; '
                              f'used={[call["name"] for call in record["web"]["calls"]]}', file=sys.stderr)
                print(('Ассистент> ' if interactive else '') + record['response'])
            except Exception as error:  # noqa: BLE001 -- never expose provider exceptions or credentials
                message = str(error) if isinstance(error, ChatError) else f'Сбой выполнения ({type(error).__name__}).'
                record['error'] = message
                record['error_details'] = error_details(error)
                print(message, file=sys.stderr)
                if args.trace_dir:
                    print(f'Диагностика: {args.trace_dir / f"turn-{turn:04d}.json"}', file=sys.stderr)
                if not interactive:
                    return 2
            finally:
                if args.trace_dir:
                    save(args.trace_dir / f'turn-{turn:04d}.json', record)
            if not interactive:
                break
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    except (OSError, ChatError) as error:
        print(f'ar12-chat: {error}', file=sys.stderr)
        return 2
    finally:
        responder.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
