"""Verify the operator's runner contract for latency-aware campaigns."""

import json
from pathlib import Path
import re
import subprocess

LATENCY_METRIC = 'ar12-f1-latency-v2'
BENCHMARK_CONTRACT = 'ar12-warm-ipc-v1'


def validate_runner_metric(metric: Path, image: str) -> None:
    if json.loads((metric / 'metric.json').read_text())['version'] != LATENCY_METRIC:
        return
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', image):
        raise ValueError('Latency-aware evaluation requires a pinned Docker image ID')
    contract = subprocess.check_output(
        ['docker', 'image', 'inspect', '--format',
         '{{index .Config.Labels "org.ar12.benchmark-contract"}}', image], text=True,
    ).strip()
    if contract != BENCHMARK_CONTRACT:
        raise ValueError('Latency-aware metric requires the trusted ar12-warm-ipc-v1 runner; rebuild the runner image')
