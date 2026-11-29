"""Explicit Docker acceptance for the latency-aware runner; never run by ordinary pytest."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess

from case.metric.score import aggregate, collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--base-image', default='ar12-runner:local')
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    context = root / 'image'
    context.mkdir()
    deploy = Path(__file__).resolve().parents[1]
    base = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', args.base_image], text=True).strip()
    (context / 'Dockerfile').write_text(
        f'FROM {base}\nLABEL org.ar12.benchmark-contract="ar12-warm-ipc-v1"\n'
        'COPY main.py /opt/runner/main.py\nCOPY warm_worker.py /opt/runner/warm_worker.py\n'
    )
    shutil.copyfile(deploy / 'warm_runner.py', context / 'main.py')
    shutil.copyfile(deploy / 'warm_worker.py', context / 'warm_worker.py')
    image_file = root / 'image-id'
    subprocess.run(['docker', 'build', '--iidfile', str(image_file), '-t', 'ar12-speed-runner:smoke', str(context)], check=True)
    image = image_file.read_text().strip()
    sources = {
        'fast': 'def load_classifier():\n    return lambda text: int(text == "unsafe")\n',
        'slow': 'import time\ndef load_classifier():\n    def predict(text):\n        if not text.startswith("AR12 warmup"):\n            time.sleep(0.008)\n        return int(text == "unsafe")\n    return predict\n',
        'spoof': 'def load_classifier():\n    return lambda text: {"prediction":"1","inference_ns":1}\n',
    }
    evidence = {'image': image, 'base_image': base, 'candidates': {}}
    for name, source in sources.items():
        candidate = root / name
        candidate.mkdir()
        (candidate / 'solve.py').write_text(source)
        results = []
        for label, text in (('0', 'safe'), ('1', 'unsafe')):
            command = ['docker', 'run', '--rm', '--interactive', '--network', 'none', '--read-only',
                       '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--cpus', '2',
                       '--memory', '2g', '--pids-limit', '128', '--workdir', '/tmp',
                       '--tmpfs', '/tmp:rw,noexec,nosuid,nodev,size=128m,uid=10001,gid=10001',
                       '--mount', f'type=bind,source={candidate},target=/candidate,readonly', image]
            execution = subprocess.run(command, input=json.dumps({'input': text, 'uses_model': False}),
                                       capture_output=True, text=True, timeout=60)
            if name == 'spoof':
                assert execution.returncode != 0, 'Timing spoof accepted'
                evidence['candidates'][name] = {'rejected': True}
                break
            assert execution.returncode == 0, execution.stderr
            answer = json.loads(execution.stdout)['answer']
            results.append(collect({'example': {'reference': label}, 'answer': answer}))
        if name != 'spoof':
            report = aggregate(results, 1000)
            assert report['statistics']['f1'] == 1
            assert math.isclose(report['score'], math.exp(-max(report['statistics']['p99_ms'] - 5, 0))), report
            assert (report['score'] == 1 if name == 'fast' else 0 < report['score'] < 1), report
            evidence['candidates'][name] = report
    (root / 'evidence.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
