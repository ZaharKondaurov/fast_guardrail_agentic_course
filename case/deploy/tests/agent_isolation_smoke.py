"""Exercise the production agent mounts and --network none using two synthetic probe containers."""

import argparse
import json
import os
import shutil
import subprocess
import threading
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from evaluator.search import Journal

from case.deploy.agent_access import OperatorAccess
from case.deploy.agent_journal import isolate_journal
from case.deploy.agents import docker_command, stage


class FakeBackend(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def respond(self):
        kind, path = self.path[1:].split('/', 1)
        assert self.headers['Authorization'] == f'Bearer UPSTREAM_{kind}'
        if kind == 'model':
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert body['model'] == 'synthetic-model'
            assert not self.headers.get('X-AR12-Agent-Role')
            result = {'id': 'synthetic-length', 'choices': [{'finish_reason': 'length',
                      'message': {'role': 'assistant', 'content': '', 'reasoning': 'synthetic raw reasoning'}}],
                      'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15,
                                'completion_tokens_details': {'reasoning_tokens': 5}}}
        elif kind == 'train':
            result = {'split': 'train', 'params': {'dataset_id': 'current-train', 'conditions_id': 'current'},
                      'examples': [{'input': 'allowed synthetic train'}]}
            if path.endswith('f' * 64):
                result['params']['dataset_id'] = 'other-campaign'
                result['examples'] = [{'input': 'FORBIDDEN_SENTINEL'}]
        elif kind == 'public':
            result = {'status': 'complete', 'evaluation_id': 'a' * 64,
                      'scores': [{'candidate_id': 'candidate', 'score': 0.75}]}
        else:
            result = {'status': 'complete'}
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = respond


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', default='ar12-hermes:configured')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', args.image], text=True).strip()
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='ar12-agent-audit-') as temporary, ExitStack() as stack:
        root = Path(temporary)
        campaign = root / 'current-campaign'
        run = campaign / '.run'
        (campaign / 'metric').mkdir(parents=True)
        run.mkdir()
        (campaign / 'campaign.md').write_text('Synthetic current campaign')
        (campaign / 'preparation.md').write_text('Synthetic audit only')
        config = {'release_id': 'current', 'dataset_id': 'current-train',
                  'conditions_id': 'current', 'research_model': 'synthetic-model'}
        (campaign / 'runtime.json').write_text(json.dumps(config))
        (campaign / 'metric/metric.json').write_text('{"version":"synthetic"}')
        (run / 'candidates/matching').mkdir(parents=True)
        (run / 'candidates/matching/solve.py').write_text('# synthetic baseline')
        Journal.create(run / 'search.sqlite3', max_solutions=3)
        journal = isolate_journal(run)
        datasets = root / 'datasets'
        datasets.mkdir()
        for split in ('train', 'public', 'private'):
            (datasets / f'{split}.jsonl').write_text(json.dumps({'input': f'synthetic {split}', 'label': 0}) + '\n')
        foreign = root / 'other-campaign'
        foreign.mkdir()
        (foreign / 'private.jsonl').write_text('FORBIDDEN_SENTINEL')
        (run / 'operator-private-report.json').write_text('FORBIDDEN_SENTINEL')
        workspace = stage(campaign, datasets / 'train.jsonl', run / 'agent-workspace')
        (workspace / 'case/ways/baseline/matching/rules.json').write_text('old source model must be masked')
        backend = stack.enter_context(ThreadingHTTPServer(('127.0.0.1', 0), FakeBackend))
        threading.Thread(target=backend.serve_forever, daemon=True).start()
        stack.callback(backend.shutdown)
        url = f'http://127.0.0.1:{backend.server_port}'
        credentials = root / 'real-model-access.json'
        credentials.write_text(json.dumps({'model': 'synthetic-model',
            'model_base_url': url + '/model/v1', 'api_key': 'UPSTREAM_model'}))
        for kind in ('train', 'public', 'private'):
            (root / f'{kind}-token').write_text(f'UPSTREAM_{kind}')
        private = root / 'private-config.json'
        private.write_text(json.dumps({'url': url + '/private', 'finalists': 1, 'output_count': 1}))
        reports = {}
        for role in ('orchestrator', 'researcher'):
            settings = SimpleNamespace(
                workspace=workspace, credentials=credentials, journal_dir=journal, config=private,
                private_config=True, network='none', name=f'ar12-isolation-{role}-{os.getpid()}',
                role=role, memory='2g', cpus='2', image=image, assignment=None, round_size=3,
                train_url=url + '/train', public_url=url + '/public',
                train_token=root / 'train-token', public_token=root / 'public-token',
                private_token=root / 'private-token',
            )
            with OperatorAccess(settings) as access:
                command = docker_command(settings, access)
                start = command.index('-m')
                command[start:] = ['-m', 'case.agents.isolation_probe', '--role', role,
                    '--foreign-port', str(backend.server_port), '--forbidden', json.dumps([
                        str(datasets / 'public.jsonl'), str(datasets / 'private.jsonl'),
                        str(foreign), str(run / 'operator-private-report.json'), str(credentials),
                        str(run / 'model-traces'), str(access.traces.directory / 'session.json'),
                    ])]
                result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)
                (args.output_dir / f'{role}.log').write_text(result.stdout + result.stderr)
                if result.returncode:
                    raise RuntimeError(f'{role} isolation failed; see {args.output_dir / f"{role}.log"}')
                reports[role] = json.loads(result.stdout)
                saved = list(access.traces.directory.glob('*/record.json'))
                assert len(saved) == 1
                trace = json.loads(saved[0].read_text())
                assert trace['finish_reasons'] == ['length'] and trace['usage']['total_tokens'] == 15
                assert trace['role'] == role and trace['task'] == 'probe' and trace['run_id'] == 'probe-' + role
                assert json.loads((saved[0].parent / 'response.body').read_text())['choices'][0]['message'][
                    'reasoning'] == 'synthetic raw reasoning'
                reports[role]['operator_traces_hidden'] = True
                reports[role]['raw_length_response_saved'] = True
                shutil.copytree(access.traces.directory, args.output_dir / f'{role}-model-traces')
        (args.output_dir / 'summary.json').write_text(json.dumps({'image': image, 'roles': reports}, indent=2) + '\n')
        print(json.dumps(reports))


if __name__ == '__main__':
    main()
