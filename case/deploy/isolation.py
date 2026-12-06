"""Launch one split evaluator in a filesystem, PID and network namespace."""

import argparse
import json
import os
import selectors
import shutil
import signal
import socket
import socketserver
import sqlite3
import subprocess
import sys
import tempfile
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import cast

from case.deploy.runner_proxy import RunnerBroker, RunnerPolicy

ROOT = Path(__file__).resolve().parents[2]
ARENA = ROOT / 'arena'


@contextmanager
def cleanup_on_termination():
    """Run the broker and namespace cleanup for a service-manager SIGTERM as well as Ctrl-C."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def terminate(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def sandbox_command(*, dataset, state, metric, journal, token, slots, stop_evidence,
                    client, proxy, http_socket, command, env, performance_state=None, split='train'):
    """Bind individual inputs; never expose the repository, shared datasets, home or Docker socket."""
    sandbox = ['bwrap', '--die-with-parent', '--new-session', '--unshare-all', '--cap-drop', 'ALL',
               '--clearenv', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp']
    for name in ('/usr', '/bin', '/lib', '/lib64'):
        path = Path(name)
        if path.is_symlink():
            sandbox.extend(['--symlink', os.readlink(path), name])
        elif path.exists():
            sandbox.extend(['--ro-bind', name, name])
    for path in (Path('/etc/ld.so.cache'), ARENA / '.venv', ARENA / 'evaluator'):
        if path.exists():
            sandbox.extend(['--ro-bind', str(path), str(path)])
    for name in ('runner_proxy.py', 'isolated_service.py', 'private.py', 'benchmark.py', 'warm_runner.py',
                 'upload_limits.py'):
        path = ROOT / 'case/deploy' / name
        sandbox.extend(['--ro-bind', str(path), str(path)])
    extension = ROOT / 'case/evaluation'
    sandbox.extend(['--ro-bind', str(extension), str(extension)])
    for path in (dataset, metric, journal, token):
        if path is not None:
            sandbox.extend(['--ro-bind', str(path), str(path)])
    if stop_evidence is not None:
        sandbox.extend(['--ro-bind', str(stop_evidence.parent), str(stop_evidence.parent)])
    for path in (state, slots):
        if path is not None:
            sandbox.extend(['--bind', str(path), str(path)])
    if performance_state is not None:
        sandbox.extend(['--bind' if split == 'train' else '--ro-bind',
                        str(performance_state), str(performance_state)])
    if not (client.parent == proxy.parent == http_socket.parent):
        raise ValueError('Evaluator control sockets must have one dedicated directory')
    sandbox.extend(['--bind', str(client.parent), '/run/ar12'])
    values = {key: str(value) for key, value in env.items() if key.startswith('ARENA_')}
    values.update({
        'PATH': f'{ARENA / ".venv/bin"}:/run/ar12:/usr/local/bin:/usr/bin:/bin',
        'PYTHONPATH': f'{ROOT}:{ARENA}', 'HOME': '/tmp', 'PYTHONDONTWRITEBYTECODE': '1',
        'AR12_EVALUATOR_ISOLATED': '1', 'AR12_HTTP_SOCKET': '/run/ar12/' + http_socket.name,
        'AR12_RUNNER_PROXY': '/run/ar12/' + proxy.name,
    })
    for key, value in sorted(values.items()):
        sandbox.extend(['--setenv', key, value])
    if performance_state is not None:
        sandbox.extend(['--setenv', 'AR12_PERFORMANCE_DIR', str(performance_state)])
    return [*sandbox, '--chdir', str(ROOT), '--remount-ro', '/', '--', *map(str, command)]


class HttpRelay(socketserver.ThreadingTCPServer):
    """Forward opaque HTTP streams to this evaluator's Unix socket, without filesystem endpoints."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, target):
        self.target = str(target)
        if ':' in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, HttpRelayRequest)


class HttpRelayRequest(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX) as upstream:
            try:
                upstream.connect(cast(HttpRelay, self.server).target)
                with selectors.DefaultSelector() as selector:
                    selector.register(self.request, selectors.EVENT_READ, upstream)
                    selector.register(upstream, selectors.EVENT_READ, self.request)
                    while selector.get_map():
                        for key, _ in selector.select(timeout=60):
                            data = cast(socket.socket, key.fileobj).recv(65536)
                            if data:
                                key.data.sendall(data)
                            else:
                                selector.unregister(key.fileobj)
                                key.data.shutdown(socket.SHUT_WR)
            except OSError:
                return


def launch(*, split, dataset, state, metric, image, host, port, command,
           journal=None, token=None, slots=None, stop_evidence=None, env=None, timeout=30,
           performance_state=None):
    if shutil.which('bwrap') is None:
        raise ValueError('Install bubblewrap: evaluators must not fall back to unrestricted host access')
    docker = shutil.which('docker')
    if docker is None:
        raise ValueError('The operator runner broker needs the Docker CLI')
    dataset, state, metric = dataset.resolve(strict=True), state.resolve(), metric.resolve(strict=True)
    if dataset.is_relative_to(state):
        raise ValueError('Dataset files must be outside the writable evaluator state')
    if journal is not None:
        journal = journal.resolve(strict=True)
        with sqlite3.connect(f'{journal.as_uri()}?mode=ro', uri=True) as connection:
            if connection.execute('PRAGMA journal_mode').fetchone()[0] == 'wal':
                raise ValueError('Use a rollback-mode journal for an isolated read-only single-file mount')
    state.mkdir(parents=True, mode=0o700, exist_ok=True)
    if performance_state is not None:
        from case.deploy.benchmark import validate_performance_directory
        performance_state = performance_state.resolve()
        performance_state.mkdir(mode=0o700, parents=True, exist_ok=True)
        validate_performance_directory(performance_state)
    reservation = f'{split}\n{dataset}\n'
    marker = state / 'isolation-split'
    try:
        with marker.open('x') as stream:
            stream.write(reservation)
    except FileExistsError:
        if marker.read_text() != reservation:
            raise ValueError('Evaluator state is already reserved for another split or dataset') from None
    if slots is not None:
        slots = slots.resolve()
        slots.mkdir(mode=0o700, parents=True, exist_ok=True)
    token = token.resolve(strict=True) if token is not None else None
    if stop_evidence is not None:
        stop_evidence = stop_evidence.resolve()
        stop_evidence.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if any(path.name != stop_evidence.name for path in stop_evidence.parent.iterdir()):
            raise ValueError('Stop evidence needs its own directory without datasets or other files')
    with tempfile.TemporaryDirectory(prefix=f'ar12-{split}-') as temporary, ExitStack() as stack:
        control = Path(temporary)
        client, proxy, http_socket = control / 'docker', control / 'runner.sock', control / 'http.sock'
        (control / 'host-netns').write_text(os.readlink('/proc/self/ns/net'))
        client.write_text(f'#!{sys.executable}\nfrom case.deploy.runner_proxy import client_main\n'
                          'raise SystemExit(client_main())\n')
        client.chmod(0o500)
        broker = stack.enter_context(RunnerBroker(
            proxy, RunnerPolicy(state, image, allow_performance=split == 'train',
                                allow_persistent=json.loads((metric / 'metric.json').read_text())['version']
                                in {'ar12-f1-latency-v4', 'ar12-f1-latency-v5'}), docker, timeout))
        relay = stack.enter_context(HttpRelay((host, port), http_socket))
        for server in (broker, relay):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            stack.callback(server.shutdown)
        isolated = sandbox_command(
            dataset=dataset, state=state, metric=metric, journal=journal, token=token,
            slots=slots, stop_evidence=stop_evidence, client=client, proxy=proxy,
            http_socket=http_socket, command=command, env=env or os.environ,
            performance_state=performance_state, split=split,
        )
        with cleanup_on_termination():
            try:
                return subprocess.run(isolated, stdin=subprocess.DEVNULL, check=False).returncode
            except KeyboardInterrupt:
                return 130


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('train', 'public', 'private'), required=True)
    for name in ('dataset', 'state', 'metric'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    for name in ('journal', 'token', 'slots', 'stop-evidence'):
        parser.add_argument(f'--{name}', type=Path)
    parser.add_argument('--runner-image', required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--runner-timeout', type=float, default=30)
    parser.add_argument('--performance-state', type=Path)
    args = parser.parse_args()
    if args.split != 'train':
        raise ValueError('Closed evaluators use case.deploy.private serve')
    return launch(
        split=args.split, dataset=args.dataset, state=args.state, metric=args.metric,
        image=args.runner_image, host=args.host, port=args.port, journal=args.journal,
        token=args.token, slots=args.slots, stop_evidence=args.stop_evidence,
        timeout=args.runner_timeout,
        performance_state=args.performance_state,
        command=[sys.executable, '-m', 'case.deploy.isolated_service'],
    )


if __name__ == '__main__':
    raise SystemExit(main())
