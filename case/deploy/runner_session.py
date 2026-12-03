"""Operator-owned persistent Docker transport; candidate code never owns the clock."""

import json
import select
import socket
import subprocess
import threading
import time
from contextlib import suppress

from case.deploy.warm_runner import (
    BENCHMARK_CONTRACT,
    exchange,
    measure_loaded,
    read_response,
)


class CandidateSession:
    def __init__(self, broker, argv):
        self.broker, self.name = broker, argv[2]
        self.closed, self.measured = False, False
        self.close_lock = threading.Lock()
        self.initial_seconds = 0.0
        self.started = time.monotonic()
        with broker.active_lock:
            if broker.closing:
                raise ValueError('Runner broker is shutting down')
            self.process = subprocess.Popen([broker.docker, *argv], stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            broker.sessions.add(self)
            broker.active.add(self.name)

    def initialize(self):
        try:
            if read_response(self.process, self.broker.runner_timeout + 15) != {'ready': True}:
                raise ValueError('Invalid candidate initialization')
            self.initial_seconds = time.monotonic() - self.started
        except BaseException:
            self.close()
            raise

    def predict(self, text):
        if self.closed:
            raise ValueError('Candidate session is closed')
        return exchange(self.process, text, self.broker.runner_timeout)

    def request(self, message):
        started = time.monotonic()
        if (isinstance(message, dict) and set(message) == {'operation', 'input'}
                and message['operation'] == 'predict' and isinstance(message['input'], str)):
            answer, _ = self.predict(message['input'])
        elif (isinstance(message, dict) and set(message) == {'operation', 'messages'}
              and message['operation'] == 'benchmark' and self.broker.policy.allow_performance
              and not self.measured):
            self.measured = True
            answer = json.dumps(measure_loaded(self, message['messages']))
        else:
            raise ValueError('Invalid persistent runner request')
        wall_seconds = time.monotonic() - started + self.initial_seconds
        self.initial_seconds = 0.0
        return {'answer': answer, 'wall_seconds': wall_seconds, 'benchmark': BENCHMARK_CONTRACT}

    def close(self):
        with self.close_lock:
            if self.closed:
                return
            self.closed = True
            self._remove()

    def _remove(self):
        # Force removal also handles a candidate stuck inside predict(). The issued
        # name belongs to this broker, never to another evaluator or campaign.
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run([self.broker.docker, 'rm', '--force', self.name],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=False)
        with suppress(OSError):
            if self.process.stdin is not None:
                self.process.stdin.close()
        with suppress(OSError, subprocess.SubprocessError):
            if self.process.poll() is None:
                self.process.terminate()
            self.process.wait(timeout=5)
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        if self.process.stdout is not None:
            self.process.stdout.close()
        with self.broker.active_lock:
            self.broker.active.discard(self.name)
            self.broker.sessions.discard(self)


def serve_session(broker, stream, message):
    """A socket lifetime owns a container lifetime, including abrupt client EOF."""
    from case.deploy.runner_proxy import receive, send

    if (not broker.policy.allow_persistent or set(message) != {'operation', 'argv'}
            or message['operation'] != 'open' or message['argv'][:1] != ['run']):
        raise ValueError('Persistent sessions are not enabled for this metric')
    argv = broker.policy.translate(message['argv'])
    session = CandidateSession(broker, argv)
    finished = threading.Event()

    def disconnected():
        # Detect evaluator death even while initialization or a benchmark is busy.
        # Peek leaves the protocol frames for the request handler to consume.
        while not finished.wait(0.05):
            try:
                readable, _, _ = select.select([stream], [], [], 0)
                if readable and stream.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b'':
                    session.close()
                    return
            except BlockingIOError:
                continue
            except OSError:
                session.close()
                return

    watcher = threading.Thread(target=disconnected, daemon=True)
    watcher.start()
    try:
        session.initialize()
        send(stream, {'ready': True, 'benchmark': BENCHMARK_CONTRACT})
        while True:
            request = receive(stream)
            if request == {'operation': 'close'}:
                session.close()
                send(stream, {'closed': True})
                return
            send(stream, session.request(request))
    finally:
        finished.set()
        session.close()
        watcher.join(timeout=1)

