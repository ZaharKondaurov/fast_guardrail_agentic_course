"""Controller-owned execution tool: fixed task seed, interpreter, environment and audit trail."""

import hashlib
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

from case.agents.reproducibility import campaign_seed, process_environment

TIMEOUT = 604800
OUTPUT_LIMIT = 40000
FILE_TOOLS = {'read_file', 'write_file', 'patch', 'search_files'}


class SeededExecution:
    def __init__(self, directory: Path, seed: int, *, python='/opt/ar12/.venv/bin/python'):
        self.directory = directory.resolve(strict=True)
        if self.directory != directory.absolute():
            raise ValueError('Research task directories must not follow symlinks')
        self.seed = campaign_seed({'seed': seed})
        self.python = str(python)
        identity = json.dumps([str(self.directory), seed])
        self.name = 'seeded_python_' + hashlib.sha256(identity.encode()).hexdigest()[:16]
        self.lock = threading.Lock()

    def register(self, registry) -> str:
        """Use a separate toolset per task; no ambient global seed is changed by a worker."""
        registry.register(name=self.name, toolset=self.name, handler=self.handle,
                          schema={
                              'name': self.name,
                              'description': ('Run Python with the task seed automatically set for Python, '
                                              'NumPy and Torch. No shell or interpreter prefix. Use argv '
                                              '["script.py", ...], ["-m", "module", ...] or ["-c", "code"]. '
                                              'Ordinary Python children inherit seeded startup. Full output '
                                              'and execution receipts are saved under seeded-executions/.'),
                              'parameters': {
                                  'type': 'object', 'additionalProperties': False,
                                  'properties': {
                                      'argv': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1},
                                      'cwd': {'type': 'string', 'description': 'Optional directory inside this task.'},
                                      'timeout_seconds': {'type': 'integer', 'minimum': 1, 'maximum': TIMEOUT},
                                  }, 'required': ['argv'],
                              },
                          }, execution_timeout=TIMEOUT + 30, max_result_size_chars=2 * OUTPUT_LIMIT + 2000)
        return self.name

    def handle(self, args, **_context) -> str:
        if not isinstance(args, dict) or set(args) - {'argv', 'cwd', 'timeout_seconds'}:
            raise ValueError('Only argv, cwd and timeout_seconds are accepted; the controller owns seed and env')
        argv = args.get('argv')
        if (not isinstance(argv, list) or not argv
                or any(not isinstance(value, str) or '\0' in value for value in argv)):
            raise TypeError('argv must be a nonempty list of strings')
        if argv[0].startswith('-') and argv[0] not in {'-c', '-m'}:
            raise ValueError('Expected a Python script, -c code or -m module; interpreter flags are forbidden')
        if argv[0] in {'-c', '-m'} and len(argv) < 2:
            raise ValueError('Missing code or module')
        cwd = (self.directory / args.get('cwd', '.')).resolve()
        if not cwd.is_relative_to(self.directory) or not cwd.is_dir():
            raise ValueError('cwd must stay inside this researcher task')
        timeout = args.get('timeout_seconds', TIMEOUT)
        if type(timeout) is not int or not 1 <= timeout <= TIMEOUT:
            raise ValueError('Invalid execution timeout')
        command = [self.python, '-m', 'case.agents.reproducibility', '--seed', str(self.seed), '--', *argv]
        env = process_environment(self.seed)
        # Include the framework explicitly even if the parent's PYTHONPATH is relative to another cwd.
        root = Path(__file__).resolve().parents[2]
        env['PYTHONPATH'] = str(root)
        with self.lock:
            runs = self.directory / 'seeded-executions'
            if runs.is_symlink():
                raise ValueError('Execution records must stay inside the task')
            runs.mkdir(exist_ok=True)
            number = max((int(path.name) for path in runs.iterdir() if path.name.isdigit()), default=0) + 1
            run = runs / f'{number:06d}'
            run.mkdir()
            record = {'state': 'running', 'seed': self.seed, 'argv': argv, 'cwd': str(cwd),
                      'interpreter': self.python, 'timeout_seconds': timeout}
            self._save(run / 'record.json', record)
            started = time.monotonic()
            try:
                with (run / 'stdout.txt').open('w') as stdout, (run / 'stderr.txt').open('w') as stderr:
                    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
                                               start_new_session=True)
                    try:
                        process.wait(timeout=timeout)
                        record.update(state='complete', exit_code=process.returncode)
                    finally:
                        # Foreground execution may not leave background training children behind.
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
            except subprocess.TimeoutExpired:
                record.update(state='timeout', exit_code=None)
            except OSError as error:
                record.update(state='failed', exit_code=None, error=str(error))
            finally:
                record['seconds'] = time.monotonic() - started
                self._save(run / 'record.json', record)
            result = {key: record[key] for key in ('state', 'seed', 'exit_code')}
            if 'error' in record:
                result['error'] = record['error']
            result['receipt'] = str(run / 'record.json')
            for name in ('stdout', 'stderr'):
                path = run / f'{name}.txt'
                with path.open(errors='replace') as stream:
                    result[name] = stream.read(OUTPUT_LIMIT)
                    result[f'{name}_truncated'] = bool(stream.read(1))
            return json.dumps(result, ensure_ascii=False)

    @staticmethod
    def _save(path: Path, value: dict) -> None:
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(path)


def restrict_execution(agent, tool: str) -> None:
    """Reject even hallucinated calls to terminal, other task tools or hidden execution tools."""
    original = agent._execute_tool_calls
    allowed = FILE_TOOLS | {tool}

    def execute(assistant_message, messages, *args, **kwargs):
        if any(call.function.name not in allowed for call in assistant_message.tool_calls):
            # Reject the whole batch before any side effect, while allowing the model to correct its call.
            for call in assistant_message.tool_calls:
                messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': json.dumps({
                    'error': f'Only file tools and {tool} are available; use the seeded tool to execute Python.',
                })})
            return None
        return original(assistant_message, messages, *args, **kwargs)

    agent._execute_tool_calls = execute
    agent._ar12_seeded_tool = tool
