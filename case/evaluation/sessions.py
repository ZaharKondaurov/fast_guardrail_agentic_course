"""One candidate session per evaluation; evaluator labels never enter the transport."""

import os
import socket
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from uuid import uuid4

from evaluator.reliability import empty_usage
from evaluator.runner import DockerRunner, HarnessRunner, SolveResult

from case.deploy.runner_proxy import receive, send
from case.deploy.warm_runner import BENCHMARK_CONTRACT

METRIC_VERSION = 'ar12-f1-latency-v5'
METRIC_VERSIONS = {'ar12-f1-latency-v4', METRIC_VERSION}


def docker_arguments(candidate, image):
    return [
        'run', '--name', f'arena-runner-{uuid4()}', '--rm', '--interactive', '--init', '--user', '10001:10001',
        '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
        '--pids-limit', '128', '--memory', '2g', '--cpus', '2', '--network', 'none',
        '--log-driver', 'none', '--workdir', '/tmp', '--tmpfs',
        '/tmp:rw,noexec,nosuid,nodev,size=128m,uid=10001,gid=10001', '--mount',
        f'type=bind,src={candidate},dst=/candidate,readonly', image,
    ]


class SessionClient:
    def __init__(self, candidate, runner):
        self.candidate, self.runner = Path(candidate), runner
        self.stream = None
        self.failed = False

    def request(self, message):
        if self.failed:
            raise ValueError('Candidate session failed')
        try:
            if self.stream is None:
                selected, parameters = (self.runner.selection(self.candidate) if isinstance(self.runner, HarnessRunner)
                                        else (self.runner, None))
                if (not isinstance(selected, DockerRunner) or parameters or selected.uses_model
                        or selected.network != 'none'):
                    raise ValueError('Persistent evaluation requires a standalone model-free classifier')
                stream = self.stream = socket.socket(socket.AF_UNIX)
                stream.settimeout(selected.timeout + 30)
                stream.connect(os.environ['AR12_RUNNER_PROXY'])
                send(stream, {'operation': 'open', 'argv': docker_arguments(self.candidate, selected.image)})
                if receive(stream) != {'ready': True, 'benchmark': BENCHMARK_CONTRACT}:
                    raise ValueError('Persistent runner initialization failed')
            self.stream.settimeout(105 * self.timeout() + 30 if message['operation'] == 'benchmark'
                                   else self.timeout() + 30)
            send(self.stream, message)
            result = receive(self.stream)
            if set(result) != {'answer', 'wall_seconds', 'benchmark'} or result['benchmark'] != BENCHMARK_CONTRACT:
                raise ValueError('Persistent runner request failed')
            return SolveResult(result['answer'], empty_usage(), result['wall_seconds'])
        except Exception:
            self.failed = True
            self.close()
            raise

    def timeout(self):
        selected = self.runner.selection(self.candidate)[0] if isinstance(self.runner, HarnessRunner) else self.runner
        return selected.timeout

    def predict(self, text):
        return self.request({'operation': 'predict', 'input': text})

    def measure(self, messages):
        return self.request({'operation': 'benchmark', 'messages': messages})

    def close(self):
        if self.stream is not None:
            if not self.failed:
                with suppress(OSError, ValueError):
                    self.stream.settimeout(30)
                    send(self.stream, {'operation': 'close'})
                    if receive(self.stream) != {'closed': True}:
                        raise ValueError('Persistent runner cleanup failed')
            self.stream.close()
            self.stream = None


CURRENT: ContextVar[SessionClient | None] = ContextVar('ar12_candidate_session', default=None)


@contextmanager
def scope(metric, candidate, runner):
    session = (SessionClient(candidate, runner) if metric.version in METRIC_VERSIONS
               and isinstance(runner, (DockerRunner, HarnessRunner)) else None)
    token = CURRENT.set(session)
    try:
        yield
    finally:
        if session is not None:
            session.close()
        CURRENT.reset(token)


def train_session(metric, runner):
    def decorate(function):
        @wraps(function)
        def evaluate(record, candidate_dir, record_path):
            with scope(metric, candidate_dir, runner):
                return function(record, candidate_dir, record_path)
        return evaluate
    return decorate


def closed_session(metric, runner):
    def decorate(function):
        @wraps(function)
        def evaluate(candidate, *args, **kwargs):
            with scope(metric, candidate['path'], runner):
                return function(candidate, *args, **kwargs)
        return evaluate
    return decorate


def session_predict(runner, candidate, text):
    session = CURRENT.get()
    return session.predict(text) if session is not None else runner(candidate, text)
