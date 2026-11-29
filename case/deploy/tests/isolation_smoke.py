"""Explicit OS-level namespace acceptance on synthetic splits; no Docker or model calls."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from case.deploy.isolation import sandbox_command
from case.deploy.tests.isolation_service_smoke import run as service_smoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='ar12-isolation-smoke-') as temporary:
        root = Path(temporary)
        datasets = root / 'datasets'
        datasets.mkdir()
        metric = root / 'metric'
        metric.mkdir()
        for split in ('train', 'public', 'private'):
            (datasets / f'{split}.jsonl').write_text(f'synthetic {split} only')
        reports = {}
        for split in ('train', 'public', 'private'):
            state, control = root / f'state-{split}', root / f'control-{split}'
            state.mkdir()
            control.mkdir()
            (control / 'docker').write_text('unused')
            script = '''import json, os, sys
from pathlib import Path
own, state, host_netns, *foreign = sys.argv[1:]
assert Path(own).read_text().startswith('synthetic ')
blocked = []
for filename in foreign:
    try:
        Path(filename).read_bytes()
    except (FileNotFoundError, PermissionError):
        blocked.append(filename)
    else:
        raise AssertionError('A foreign split was readable')
assert os.readlink('/proc/self/ns/net') != host_netns
assert not Path('/var/run/docker.sock').exists()
Path(state, 'proof.json').write_text(json.dumps({
    'own_dataset_readable': True, 'foreign_splits_blocked': len(blocked),
    'separate_network_namespace': True, 'docker_socket_visible': False,
}))
'''
            command = sandbox_command(
                dataset=datasets / f'{split}.jsonl', state=state, metric=metric,
                journal=None, token=None, slots=None, stop_evidence=None,
                client=control / 'docker', proxy=control / 'runner.sock', http_socket=control / 'http.sock',
                command=[sys.executable, '-c', script, str(datasets / f'{split}.jsonl'),
                         str(state), os.readlink('/proc/self/ns/net'),
                         *[str(datasets / f'{other}.jsonl') for other in ('train', 'public', 'private')
                           if other != split]], env={},
            )
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            (args.output_dir / f'{split}.stderr.log').write_text(result.stderr)
            if result.returncode:
                raise RuntimeError(f'{split} namespace failed: {result.stderr.strip()}')
            reports[split] = json.loads((state / 'proof.json').read_text())
    (args.output_dir / 'summary.json').write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps(reports))
    print(json.dumps({'services': service_smoke(args.output_dir)}))


if __name__ == '__main__':
    main()
