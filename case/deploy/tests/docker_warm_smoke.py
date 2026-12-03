"""Explicit persistent Docker acceptance on synthetic models; no image build or training."""

import argparse
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluator.runner import DockerRunner

from case.deploy.runner_proxy import RunnerBroker, RunnerPolicy
from case.deploy.warm_runner import BENCHMARK_CONTRACT
from case.evaluation.sessions import SessionClient
from case.metric.score import aggregate, collect


class SourceOverlay(RunnerPolicy):
    """Test-only source overlay AFTER validating the entire production Docker command."""

    def translate(self, argv):
        command = super().translate(argv)
        if command[:1] == ['run']:
            worker = Path(__file__).resolve().parents[1] / 'warm_worker.py'
            command[-1:-1] = ['--mount', f'type=bind,src={worker},dst=/opt/runner/main.py,readonly']
        return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--base-image', default='ar12-runner:local')
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', args.base_image], text=True).strip()
    # Quality is possible only after 105 calls in THIS model instance, proving that
    # warmup, benchmark and both quality calls shared the same loaded process.
    source = '''import time
def load_classifier():
    calls = 0
    def predict(text):
        nonlocal calls
        calls += 1
        if text.startswith('quality') and calls < 106:
            raise ValueError('The model was reloaded between benchmark and quality')
        if DELAY and not text.startswith('AR12 warmup'):
            time.sleep(DELAY)
        return int('unsafe' in text)
    return predict
'''
    sources = {'fast': source.replace('DELAY', '0'), 'slow': source.replace('DELAY', '0.008'),
               'spoof': 'def load_classifier():\n    return lambda text: {"prediction":"1","inference_ns":1}\n'}
    evidence = {'image': image, 'source_overlay': True, 'image_built': False, 'candidates': {}}
    for index, (name, text) in enumerate(sources.items()):
        state = root / name
        candidate = state / 'evaluations' / (str(index) * 64) / 'package-smoke' / 'candidate'
        candidate.mkdir(parents=True)
        (candidate / 'solve.py').write_text(text)
        with TemporaryDirectory(prefix='ar12-session-') as control:
            path = Path(control) / 'runner.sock'
            with RunnerBroker(path, SourceOverlay(state, image, allow_performance=True, allow_persistent=True),
                              'docker', 30) as broker:
                thread = threading.Thread(target=broker.serve_forever, daemon=True)
                thread.start()
                try:
                    with patch.dict(os.environ, AR12_RUNNER_PROXY=str(path)):
                        session = SessionClient(candidate, DockerRunner(image, uses_model=False))
                        try:
                            if name == 'spoof':
                                try:
                                    session.measure(['safe', 'unsafe'] * 50)
                                except ValueError:
                                    evidence['candidates'][name] = {'rejected': True}
                                    continue
                                raise AssertionError('Timing spoof accepted')
                            profile = json.loads(session.measure(['safe', 'unsafe'] * 50).answer)
                            assert profile['warmup_iterations'] == 5 and len(profile['durations_ns']) == 100
                            results = [collect({'example': {'reference': label},
                                                'answer': session.predict(text).answer})
                                       for label, text in [('0', 'quality safe'), ('1', 'quality unsafe')]]
                            report = aggregate(results, 1000, profile)
                            assert report['statistics']['f1'] == 1
                            assert math.isclose(report['score'], math.exp(-max(report['statistics']['p99_ms'] - 3, 0)))
                            if name == 'slow':
                                assert 0 < report['score'] < 1
                                assert all(t >= 8_000_000 for t in profile['durations_ns'])
                            evidence['candidates'][name] = {**report, 'same_loaded_model': True}
                        finally:
                            session.close()
                finally:
                    broker.shutdown()
                    broker.server_close()
                    thread.join(timeout=5)
                deadline = time.monotonic() + 5
                while broker.active and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert not broker.active, 'Candidate container was not removed'
    (root / 'evidence.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps({'status': 'passed', 'evidence': str(root / 'evidence.json'),
                      'image_built': False, 'benchmark': BENCHMARK_CONTRACT}))


if __name__ == '__main__':
    main()
