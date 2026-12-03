"""Verify the operator's runner contract for latency-aware campaigns."""

import json
import re
import subprocess
from pathlib import Path

LATENCY_METRIC = 'ar12-f1-latency-v5'
BENCHMARK_CONTRACT = 'ar12-persistent-train-v1'
CONTRACTS = {'ar12-f1-latency-v2': 'ar12-warm-ipc-v1',
             'ar12-f1-latency-v3': 'ar12-train-performance-v1',
             'ar12-f1-latency-v4': BENCHMARK_CONTRACT, LATENCY_METRIC: BENCHMARK_CONTRACT}


def validate_performance_directory(directory: Path) -> None:
    if directory.stat().st_mode & 0o077:
        raise ValueError('Performance storage must be accessible only to its owner')
    for path in directory.iterdir():
        if (path.is_symlink() or not path.is_file()
                or not re.fullmatch(r'[0-9a-f]{64}\.(json|lock)|\.profile-[\w-]+\.tmp', path.name)):
            raise ValueError('Performance storage must contain only this campaign profiles and locks')


def validate_runner_metric(metric: Path, image: str) -> None:
    expected = CONTRACTS.get(json.loads((metric / 'metric.json').read_text())['version'])
    if expected is None:
        return
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', image):
        raise ValueError('Latency-aware evaluation requires a pinned Docker image ID')
    contract = subprocess.check_output(
        ['docker', 'image', 'inspect', '--format',
         '{{index .Config.Labels "org.ar12.benchmark-contract"}}', image], text=True,
    ).strip()
    if contract != expected:
        raise ValueError(f'Latency-aware metric requires the trusted {expected} runner; rebuild the runner image')
