"""Operator-side broker for a fixed, model-free runner; never expose the Docker socket."""

import base64
import json
import os
import re
import secrets
import socket
import socketserver
import struct
import subprocess
import sys
import threading
from contextlib import suppress
from pathlib import Path
from typing import cast

MAX_FRAME = 24 * 1024 * 1024
CONTRACT_FORMAT = '{{index .Config.Labels "org.ar12.benchmark-contract"}}'


class RunnerPolicy:
    def __init__(self, state, image, *, allow_performance=False, allow_persistent=False):
        if not re.fullmatch(r'sha256:[0-9a-f]{64}', image):
            raise ValueError('An isolated evaluator requires a pinned runner image ID')
        self.state, self.image = Path(state).resolve(), image
        self.allow_performance = allow_performance
        self.allow_persistent = allow_persistent
        self.names = set()
        self.namespace = secrets.token_hex(8)
        self.lock = threading.Lock()

    def validate(self, argv):
        if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
            raise ValueError('Invalid Docker request')
        if argv == ['image', 'inspect', '--format', CONTRACT_FORMAT, self.image]:
            return
        if len(argv) == 3 and argv[:2] == ['rm', '--force']:
            with self.lock:
                if argv[2] in self.names:
                    return
            raise ValueError('Container was not issued by this evaluator')
        name = argv[2] if len(argv) > 2 else ''
        if not re.fullmatch(r'arena-runner-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', name):
            raise ValueError('Invalid runner container name')
        prefix = [
            'run', '--name', name, '--rm', '--interactive', '--init', '--user', '10001:10001',
            '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
            '--pids-limit', '128', '--memory', '2g', '--cpus', '2', '--network', 'none',
            '--log-driver', 'none', '--workdir', '/tmp', '--tmpfs',
            '/tmp:rw,noexec,nosuid,nodev,size=128m,uid=10001,gid=10001', '--mount',
        ]
        if argv[:-2] != prefix or argv[-1] != self.image:
            raise ValueError('Only the fixed model-free runner contract is allowed')
        mount = argv[-2]
        start, end = 'type=bind,src=', ',dst=/candidate,readonly'
        if not mount.startswith(start) or not mount.endswith(end):
            raise ValueError('Only a read-only candidate mount is allowed')
        source = Path(mount[len(start):-len(end)])
        if (not source.is_absolute() or source.resolve() != source or not source.is_dir()
                or any(char in str(source) for char in ',\n\r\x00')
                or not source.is_relative_to(self.state)):
            raise ValueError('Candidate must be inside this evaluator state without symlinks')
        relative = source.relative_to(self.state).as_posix()
        train = r'evaluations/[0-9a-f]{64}/package-[\w-]+/candidate'
        closed = r'candidates/[0-9a-f]{64}/[0-9a-f]{64}-[\w-]+/[A-Za-z0-9_-]{1,64}'
        if not re.fullmatch(train, relative) and not re.fullmatch(closed, relative):
            raise ValueError('Only a materialized candidate package may be mounted')
        with self.lock:
            self.names.add(name)

    def translate(self, argv):
        self.validate(argv)
        if argv[:1] in (['run'], ['rm']):
            argv = list(argv)
            argv[2] = f'ar12-isolated-{self.namespace}-{argv[2]}'
        return argv


def receive(stream):
    def exact(size):
        data = bytearray()
        while len(data) < size:
            chunk = stream.recv(size - len(data))
            if not chunk:
                raise ValueError('Truncated broker message')
            data.extend(chunk)
        return data

    size = struct.unpack('!I', exact(4))[0]
    if size > MAX_FRAME:
        raise ValueError('Broker message too large')
    return json.loads(exact(size))


def send(stream, value):
    data = json.dumps(value).encode()
    if len(data) > MAX_FRAME:
        raise ValueError('Broker message too large')
    stream.sendall(struct.pack('!I', len(data)) + data)


class RunnerBroker(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path, policy, docker, timeout):
        self.policy, self.docker, self.runner_timeout = policy, docker, float(timeout)
        self.active = set()
        self.sessions = set()
        self.connections = set()
        self.closing = False
        self.active_lock = threading.Lock()
        super().__init__(str(path), BrokerRequest)
        os.chmod(path, 0o600)

    def server_close(self):
        super().server_close()
        with self.active_lock:
            self.closing = True
            sessions = list(self.sessions)
            connections = list(self.connections)
        for stream in connections:
            with suppress(OSError):
                stream.shutdown(socket.SHUT_RDWR)
        for session in sessions:
            session.close()
        with self.active_lock:
            active = list(self.active)
        for name in active:
            with suppress(OSError, subprocess.SubprocessError):
                subprocess.run([self.docker, 'rm', '--force', name],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=15, check=False)

    def execute(self, message):
        from evaluator.runner import DockerRunner

        if not isinstance(message, dict) or set(message) != {'argv', 'input'}:
            raise ValueError('Invalid broker request')
        argv = self.policy.translate(message['argv'])
        data = base64.b64decode(message['input'], validate=True)
        if argv[0] == 'run':
            if self.policy.allow_persistent:
                raise ValueError('This metric requires a persistent candidate session')
            task = json.loads(data)
            parameters = task.get('parameters', {}) if isinstance(task, dict) else None
            performance = (self.policy.allow_performance
                           and parameters == {'ar12_performance': 'ar12-train-performance-v1'})
            if (not isinstance(task, dict) or task.get('uses_model') is not False
                    or not isinstance(task.get('input'), str)
                    or task.get('operation', 'solve') != 'solve' or (parameters != {} and not performance)):
                raise ValueError('Only model-free quality tasks or train-owned performance tasks are allowed')
            if performance:
                messages = json.loads(task['input'])
                if (not isinstance(messages, list) or len(messages) != 100
                        or any(not isinstance(text, str) for text in messages)):
                    raise ValueError('A performance task requires exactly 100 train messages')
        elif data:
            raise ValueError('This Docker command does not accept input')
        process = subprocess.Popen([self.docker, *argv], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        if argv[0] == 'run':
            with self.active_lock:
                self.active.add(argv[2])
        try:
            # Reuse Arena's bounded, timed pipe exchange; never spool unlimited candidate output.
            runner = DockerRunner(image=self.policy.image, uses_model=False, timeout=self.runner_timeout + 15)
            raw = runner._exchange(process, data)
            return {'returncode': 0, 'stdout': base64.b64encode(raw).decode(), 'stderr': ''}
        except BaseException:
            with suppress(OSError, subprocess.SubprocessError):
                process.kill()
                process.wait(timeout=5)
            if argv[0] == 'run':
                with suppress(OSError, subprocess.SubprocessError):
                    subprocess.run([self.docker, 'rm', '--force', argv[2]],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=15, check=False)
            raise
        finally:
            if process.stdin is not None:
                process.stdin.close()
            if process.stdout is not None:
                process.stdout.close()
            if argv[0] == 'run':
                with self.active_lock:
                    self.active.discard(argv[2])


class BrokerRequest(socketserver.BaseRequestHandler):
    def setup(self):
        broker = cast(RunnerBroker, self.server)
        with broker.active_lock:
            broker.connections.add(self.request)

    def finish(self):
        broker = cast(RunnerBroker, self.server)
        with broker.active_lock:
            broker.connections.discard(self.request)

    def handle(self):
        self.request.settimeout(3600)
        try:
            message = receive(self.request)
            if isinstance(message, dict) and message.get('operation') == 'open':
                from case.deploy.runner_session import serve_session
                serve_session(cast(RunnerBroker, self.server), self.request, message)
                return
            result = cast(RunnerBroker, self.server).execute(message)
        except Exception:  # noqa: BLE001 -- do not expose the operator's host details.
            result = {'returncode': 126, 'stdout': '',
                      'stderr': base64.b64encode(b'Runner broker rejected the request\n').decode()}
        with suppress(OSError):
            send(self.request, result)


def client_main():
    argv = sys.argv[1:]
    data = sys.stdin.buffer.read(16 * 1024 * 1024 + 1) if argv[:1] == ['run'] else b''
    if len(data) > 16 * 1024 * 1024:
        return 126
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(os.environ['AR12_RUNNER_PROXY'])
        send(stream, {'argv': argv, 'input': base64.b64encode(data).decode()})
        result = receive(stream)
    sys.stdout.buffer.write(base64.b64decode(result['stdout'], validate=True))
    sys.stderr.buffer.write(base64.b64decode(result['stderr'], validate=True))
    return result['returncode']
