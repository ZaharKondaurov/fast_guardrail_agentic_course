"""Synthetic isolation probe; never imports Hermes or calls a real model."""

import argparse
import http.client
import json
import socket
from pathlib import Path

from case.agents.access_bridge import bridges


def request(port, method, path, payload=None, *, headers=None):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        connection.request(method, path, body=json.dumps(payload) if payload is not None else None,
                           headers={'Content-Type': 'application/json', **(headers or {})})
        response = connection.getresponse()
        return response.status, response.read().decode()
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', required=True)
    parser.add_argument('--forbidden', type=json.loads, required=True)
    parser.add_argument('--foreign-port', type=int, required=True)
    args = parser.parse_args()
    for filename in args.forbidden:
        assert not Path(filename).exists(), f'Forbidden path is visible: {filename}'
    assert not Path('/var/run/docker.sock').exists()
    assert not Path('/workspace/case/campaign').exists()
    assert not Path('/workspace/case/ways/baseline/matching/rules.json').exists()
    assert not Path('/search/operator-private-report.json').exists()
    assert all(path.name.startswith('search.sqlite3') for path in Path('/search').iterdir())
    assert Path('/workspace/data/train.jsonl').read_text()
    for filename in ('/workspace/data/train.jsonl', '/workspace/campaign/runtime.json',
                     '/workspace/campaign/metric/metric.json', '/workspace/.agent-origin.json'):
        try:
            with Path(filename).open('a') as stream:
                stream.write('must not be writable')
        except OSError:
            pass
        else:
            raise AssertionError(f'Frozen input was writable: {filename}')
    work = Path('/workspace/campaign/work')
    work.mkdir(exist_ok=True)
    (work / f'{args.role}-proof.txt').write_text('own campaign is writable')
    for path in Path('/run/arena').iterdir():
        if path.is_file():
            assert 'UPSTREAM_' not in path.read_text(), 'An upstream credential was exposed'
    for address in [('1.1.1.1', 443), ('127.0.0.1', args.foreign_port)]:
        with socket.socket() as stream:
            stream.settimeout(1)
            assert stream.connect_ex(address) != 0, 'Unrestricted network or host API access'
    with bridges(Path('/run/arena/routes.json')):
        status, body = request(18760, 'POST', '/v1/chat/completions',
            {'model': 'synthetic-model', 'messages': [{'role': 'user', 'content': 'test'}]},
            headers={'X-AR12-Agent-Role': args.role, 'X-AR12-Agent-Task': 'probe',
                     'X-AR12-Agent-Run': 'probe-' + args.role})
        assert status == 200 and json.loads(body)['choices']
        status, _ = request(18760, 'POST', '/v1/chat/completions', {'model': 'foreign', 'messages': []})
        assert status == 502
        for port in (18765, 18767, 18766):
            status, body = request(port, 'GET', '/raw/private.jsonl')
            assert status == 502 and 'FORBIDDEN_SENTINEL' not in body
            status, body = request(port, 'GET', '/v1/evaluations?campaign=other')
            assert status == 502 and 'FORBIDDEN_SENTINEL' not in body
        status, body = request(18765, 'GET', '/v1/evaluations/' + 'a' * 64)
        assert status == 200 and json.loads(body)['split'] == 'train'
        status, body = request(18765, 'GET', '/v1/evaluations/' + 'f' * 64)
        assert status == 502 and 'FORBIDDEN_SENTINEL' not in body
        status, body = request(18767, 'GET', '/v1/evaluations/' + 'a' * 64)
        assert status == 200 and set(json.loads(body)) == {'status', 'evaluation_id', 'scores'}
        status, body = request(18766, 'GET', '/v1/evaluations')
        assert status == 200 and json.loads(body) == {'status': 'complete'}
    print(json.dumps({'role': args.role, 'closed_data_blocked': True, 'other_campaigns_blocked': True,
                      'operator_state_blocked': True, 'upstream_secrets_hidden': True,
                      'outbound_network_blocked': True, 'frozen_inputs_readonly': True,
                      'own_api_routes_work': True, 'real_model_calls': 0}))


if __name__ == '__main__':
    main()
