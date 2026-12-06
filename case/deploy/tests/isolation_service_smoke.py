"""Real isolated HTTP services and runner protocol, using a fake executable instead of Docker."""

import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from evaluator.client import pack_candidate
from evaluator.contracts import Submission
from evaluator.metric_package import freeze_metric
from evaluator.search import Journal, Resources

from case.deploy import isolation

IMAGE = 'sha256:' + 'a' * 64
CASE = Path(__file__).resolve().parents[2]


def child(config):
    real_which = isolation.shutil.which
    isolation.shutil.which = lambda name: config['fake_docker'] if name == 'docker' else real_which(name)
    paths = {key: Path(config[key]) for key in ('dataset', 'state', 'metric', 'journal', 'token')}
    split = config['split']
    if split == 'train':
        command = [sys.executable, '-m', 'case.deploy.isolated_service']
        env = {
            'ARENA_DATASET_PATH': str(paths['dataset']), 'ARENA_STATE_DIR': str(paths['state']),
            'ARENA_METRIC_PATH': str(paths['metric']), 'ARENA_TOKEN_FILE': str(paths['token']),
            'ARENA_RUNNER_IMAGE': IMAGE, 'ARENA_USES_MODEL': 'false', 'ARENA_RUNNER_NETWORK': 'none',
            'ARENA_RELEASE_ID': 'smoke', 'ARENA_CAMPAIGN_ID': 'smoke', 'ARENA_CASE_ID': 'smoke',
            'ARENA_DATASET_ID': 'smoke-train', 'ARENA_CONDITIONS_ID': 'smoke',
            'ARENA_EXECUTION_SLOTS': '1', 'ARENA_TRAIN_TRACKING': 'false',
        }
    else:
        command = [sys.executable, '-m', 'case.deploy.private', 'serve', '--split', split,
                   '--dataset', str(paths['dataset']), '--state', str(paths['state']),
                   '--metric', str(paths['metric']), '--journal', str(paths['journal']),
                   '--runner-image', IMAGE, '--release-id', 'smoke', '--max-solutions', '1',
                   '--finalists', '1', '--winners', '1']
        env = {}
    return isolation.launch(
        split=split, dataset=paths['dataset'], state=paths['state'], metric=paths['metric'],
        image=IMAGE, host='127.0.0.1', port=config['port'], command=command,
        journal=paths['journal'] if split != 'train' else None,
        token=paths['token'] if split == 'train' else None, env=env,
        performance_state=Path(config['performance_state']),
    )


def run(output):
    with TemporaryDirectory(prefix='ar12-isolated-http-') as temporary:
        root = Path(temporary)
        source = root / 'metric-source'
        source.mkdir()
        for name in ('score.py', 'metric.json'):
            (source / name).write_bytes((CASE / 'metric' / name).read_bytes())
        metric = root / 'metric'
        freeze_metric(source, metric)
        fake = root / 'fake-docker'
        audit = root / 'runner-audit.jsonl'
        fake.write_text(f'#!{sys.executable}\nAUDIT = {str(audit)!r}\n' + '''import json, sys
def log(value):
    with open(AUDIT, 'a') as stream: stream.write(json.dumps(value) + '\\n')
if sys.argv[1:3] == ['image', 'inspect']:
    print('ar12-persistent-train-v1')
elif sys.argv[1] == 'rm':
    log({'remove': sys.argv[-1]})
else:
    log({'start': sys.argv[sys.argv.index('--name') + 1]})
    print(json.dumps({'ready': True}), flush=True)
    for line in sys.stdin:
        task = json.loads(line)
        log({'input': task['input']})
        print(json.dumps({'id': task['id'], 'prediction': str(int('unsafe' in task['input']))}), flush=True)
''')
        fake.chmod(0o500)
        package = root / 'candidate'
        package.mkdir()
        (package / 'solve.py').write_text('def load_classifier():\n    return lambda text: 0\n')
        bundle = Submission(candidates=[pack_candidate('test', package)])
        journal = root / 'journal.sqlite3'
        history = Journal.create(journal, max_solutions=1)
        history.propose('test', package, hypothesis='synthetic smoke', change='test', resources=Resources(0, 0))
        history.finalize(bundle)
        results = {}
        performance = root / 'performance'
        performance.mkdir(mode=0o700)
        for split in ('train', 'public', 'private'):
            before = len(audit.read_text().splitlines()) if audit.exists() else 0
            dataset, state = root / f'{split}.jsonl', root / f'{split}-state'
            dataset.write_text(''.join(json.dumps({'id': f'{split}-{label}', 'input': text,
                                                  'reference': str(label)}) + '\n'
                                       for label, text in [(0, 'safe'), (1, 'unsafe')]))
            state.mkdir(mode=0o700)
            token = state / 'submit-token'
            token.write_text('synthetic-token\n')
            token.chmod(0o600)
            with socket.socket() as reserved:
                reserved.bind(('127.0.0.1', 0))
                port = reserved.getsockname()[1]
            config = root / f'{split}-config.json'
            config.write_text(json.dumps({'split': split, 'dataset': str(dataset), 'state': str(state),
                                          'metric': str(metric), 'journal': str(journal),
                                          'performance_state': str(performance),
                                          'token': str(token), 'fake_docker': str(fake), 'port': port}))
            with (output / f'{split}.service.log').open('w') as log:
                process = subprocess.Popen(
                    [sys.executable, '-m', 'case.deploy.tests.isolation_service_smoke', str(config)],
                    stdout=log, stderr=subprocess.STDOUT,
                )
                try:
                    url = f'http://127.0.0.1:{port}'
                    with httpx.Client(trust_env=False, timeout=5) as client:
                        deadline = time.monotonic() + 30
                        while True:
                            try:
                                response = client.get(url + '/healthz')
                                if response.status_code == 200:
                                    break
                            except httpx.HTTPError:
                                pass
                            if process.poll() is not None or time.monotonic() > deadline:
                                raise RuntimeError(f'{split} did not start; see {output / f"{split}.service.log"}')
                            time.sleep(0.1)
                        headers = {'Authorization': 'Bearer synthetic-token'}
                        payload = ({'candidate': bundle.candidates[0].model_dump(), 'example_ids': None}
                                   if split == 'train' else bundle.model_dump())
                        submitted = client.post(url + '/v1/evaluations', headers=headers, json=payload)
                        assert submitted.status_code in (200, 202), submitted.text
                        evaluation_id = submitted.json().get('evaluation_id')
                        endpoint = url + '/v1/evaluations' + (f'/{evaluation_id}' if evaluation_id else '')
                        deadline = time.monotonic() + 30
                        while True:
                            result = client.get(endpoint, headers=headers).json()
                            if result['status'] not in ('running', 'RUNNING'):
                                break
                            if time.monotonic() > deadline:
                                raise TimeoutError('Synthetic evaluation did not complete')
                            time.sleep(0.1)
                        assert result['status'] in ('complete', 'FINISHED'), result
                        if split == 'public':
                            assert result['scores'] == [{'candidate_id': 'test', 'score': 1}]
                        elif split == 'private':
                            assert result == {'status': 'complete'}
                        else:
                            assert result['metrics']['score'] == 1
                        results[split] = {'http_api': 'passed', 'runner_proxy': 'passed',
                                          'fake_runner': True, 'docker_used': False}
                finally:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            recorded = [json.loads(line) for line in audit.read_text().splitlines()[before:]]
            inputs = [row['input'] for row in recorded if 'input' in row]
            assert len([row for row in recorded if 'start' in row]) == 1, recorded
            assert len([row for row in recorded if 'remove' in row]) == 1, recorded
            assert len(inputs) == (107 if split == 'train' else 2), inputs
            if split == 'train':
                assert sum(text.startswith('AR12 warmup') for text in inputs) == 5
                assert set(inputs[5:105]) == {'safe', 'unsafe'}
            else:
                assert inputs == ['safe', 'unsafe']
            results[split].update(containers_started=1, prediction_calls=len(inputs))
        (output / 'services.json').write_text(json.dumps(results, indent=2) + '\n')
        return results


if __name__ == '__main__':
    raise SystemExit(child(json.loads(Path(sys.argv[1]).read_text())))
