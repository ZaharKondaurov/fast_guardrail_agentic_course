"""Persistent broker lifecycle and trust boundaries, without a Docker daemon."""

import json
import socket
import sys
import threading
import time

import pytest
from evaluator.runner import DockerRunner

from case.deploy.runner_proxy import RunnerBroker, RunnerPolicy, receive, send
from case.evaluation.sessions import SessionClient, docker_arguments

IMAGE = 'sha256:' + 'a' * 64


@pytest.fixture
def broker(tmp_path, monkeypatch):
    state = tmp_path / 'state'
    candidate = state / 'evaluations' / ('a' * 64) / 'package-test' / 'candidate'
    candidate.mkdir(parents=True)
    audit = tmp_path / 'audit.jsonl'
    docker = tmp_path / 'docker'
    docker.write_text(f'#!{sys.executable}\n' + f'AUDIT = {str(audit)!r}\n' + '''import json, sys, time
def log(value):
    with open(AUDIT, 'a') as stream: stream.write(json.dumps(value) + '\\n')
if sys.argv[1] == 'rm':
    log({'remove': sys.argv[-1]})
    sys.exit(0)
log({'start': sys.argv[sys.argv.index('--name') + 1]})
print(json.dumps({'ready': True}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    log({'input': request['input']})
    if request['input'] == 'bad':
        print(json.dumps({'id': request['id'], 'prediction': {'duration': 1}}), flush=True)
    elif request['input'] == 'hang':
        time.sleep(30)
    else:
        print(json.dumps({'id': request['id'], 'prediction': str(int('unsafe' in request['input']))}), flush=True)
''')
    docker.chmod(0o500)
    path = tmp_path / 'broker.sock'
    server = RunnerBroker(path, RunnerPolicy(state, IMAGE, allow_performance=True, allow_persistent=True),
                          str(docker), 0.2)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv('AR12_RUNNER_PROXY', str(path))
    try:
        yield server, candidate, audit
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def wait_clean(server):
    deadline = time.monotonic() + 3
    while server.sessions and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not server.sessions and not server.active


def client(candidate):
    return SessionClient(candidate, DockerRunner(IMAGE, uses_model=False, timeout=0.2))


def test_one_container_for_warmup_measurements_and_all_quality_answers(broker):
    server, candidate, audit = broker
    session = client(candidate)
    try:
        profile = json.loads(session.measure(['train'] * 100).answer)
        assert len(profile['durations_ns']) == 100 and all(t > 0 for t in profile['durations_ns'])
        assert session.predict('safe').answer == '0'
        assert session.predict('unsafe').answer == '1'
    finally:
        session.close()
    wait_clean(server)
    recorded = events(audit)
    assert len([row for row in recorded if 'start' in row]) == 1
    texts = [row['input'] for row in recorded if 'input' in row]
    assert len(texts) == 107
    assert all(text.startswith('AR12 warmup') for text in texts[:5])
    assert texts[5:105] == ['train'] * 100 and texts[-2:] == ['safe', 'unsafe']
    assert len([row for row in recorded if 'remove' in row]) == 1


def test_public_session_has_one_model_load_and_no_benchmark(broker):
    server, candidate, audit = broker
    server.policy.allow_performance = False
    session = client(candidate)
    try:
        assert session.predict('safe').answer == '0'
        assert session.predict('unsafe').answer == '1'
    finally:
        session.close()
    wait_clean(server)
    assert len([row for row in events(audit) if 'start' in row]) == 1
    assert [row['input'] for row in events(audit) if 'input' in row] == ['safe', 'unsafe']
    rejected = client(candidate)
    with pytest.raises(ValueError):
        rejected.measure(['closed data'] * 100)
    wait_clean(server)
    assert not any(row.get('input') == 'closed data' for row in events(audit))


@pytest.mark.parametrize('text', ['bad', 'hang'])
def test_bad_or_hung_candidate_is_removed_and_never_restarted_per_example(broker, text):
    server, candidate, audit = broker
    session = client(candidate)
    with pytest.raises(ValueError):
        session.predict(text)
    with pytest.raises(ValueError, match='failed'):
        session.predict('safe')
    wait_clean(server)
    assert len([row for row in events(audit) if 'start' in row]) == 1


def test_disconnect_without_close_removes_the_container(broker):
    server, candidate, _ = broker
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(str(server.server_address))
        send(stream, {'operation': 'open', 'argv': docker_arguments(candidate, IMAGE)})
        assert receive(stream)['ready']
    wait_clean(server)


def test_disconnect_during_prediction_cancels_it_without_waiting_for_the_timeout(broker):
    server, candidate, audit = broker
    server.runner_timeout = 10
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(str(server.server_address))
        send(stream, {'operation': 'open', 'argv': docker_arguments(candidate, IMAGE)})
        assert receive(stream)['ready']
        send(stream, {'operation': 'predict', 'input': 'hang'})
        deadline = time.monotonic() + 1
        while not any(row.get('input') == 'hang' for row in events(audit)):
            assert time.monotonic() < deadline
            time.sleep(0.01)
    started = time.monotonic()
    wait_clean(server)
    assert time.monotonic() - started < 1


def test_broker_shutdown_removes_live_sessions(broker):
    server, candidate, audit = broker
    session = client(candidate)
    assert session.predict('safe').answer == '0'
    server.server_close()
    wait_clean(server)
    session.close()
    assert len([row for row in events(audit) if 'remove' in row]) == 1


def test_session_cannot_mount_another_state(broker, tmp_path):
    server, _, audit = broker
    foreign = tmp_path / 'foreign'
    foreign.mkdir()
    session = client(foreign)
    with pytest.raises(ValueError):
        session.predict('safe')
    assert not events(audit)
    assert not server.sessions


def test_second_benchmark_is_rejected_without_running_more_inputs(broker):
    server, candidate, audit = broker
    session = client(candidate)
    session.measure(['train'] * 100)
    with pytest.raises(ValueError):
        session.measure(['train'] * 100)
    wait_clean(server)
    assert len([row for row in events(audit) if 'input' in row]) == 105
