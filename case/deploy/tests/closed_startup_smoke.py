"""Check real public/private namespace startup and health, without evaluations or model calls."""

import argparse
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from tempfile import mkdtemp

import httpx

ROOT = Path(__file__).resolve().parents[3]


def run(campaign: Path, output: Path) -> dict:
    results = {}
    for split, port in [('public', 8767), ('private', 8766)]:
        # Do not mistake an already-running evaluator for the process being tested.
        with socket.socket() as reserved:
            reserved.bind(('127.0.0.1', port))
        log_path = output / f'{split}.log'
        with log_path.open('w') as log:
            process = subprocess.Popen(
                ['bash', 'case/deploy/e2e.sh', split], cwd=ROOT,
                env={**os.environ, 'AR12_CAMPAIGN': str(campaign), 'AR12_BIND_HOST': '127.0.0.1'},
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            try:
                deadline = time.monotonic() + 30
                with httpx.Client(trust_env=False, timeout=1) as client:
                    while True:
                        if process.poll() is not None:
                            raise RuntimeError(f'{split} exited during startup; see {log_path}')
                        try:
                            response = client.get(f'http://127.0.0.1:{port}/healthz')
                            if response.status_code == 200 and response.json() == {'status': 'ok'}:
                                break
                        except httpx.HTTPError:
                            pass
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f'{split} did not become healthy; see {log_path}')
                        time.sleep(0.1)
                results[split] = {'status': 'healthy', 'evaluations_submitted': 0}
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
    report = {'status': 'passed', 'services': results, 'model_calls': 0,
              'services_stopped_after_check': True}
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve(strict=True)
    output = Path(mkdtemp(prefix='closed-startup-', dir=campaign / '.run'))
    print(f'Startup check logs: {output}', flush=True)
    print(json.dumps(run(campaign, output)))


if __name__ == '__main__':
    main()
