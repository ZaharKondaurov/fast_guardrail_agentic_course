"""The local CLI benchmarks train once and reuses the same model profile on both closed splits."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize('train_quality', [False, True])
def test_local_train_profile_is_reused_without_more_warmup_calls(tmp_path, train_quality):
    root = Path(__file__).resolve().parents[4]
    workspace = tmp_path / 'workspace'
    for name in ('case/ways/baseline/evaluate.py', 'case/deploy/warm_runner.py',
                 'case/deploy/warm_runner_once.py', 'case/deploy/warm_worker.py', 'case/metric/score.py'):
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
    package = workspace / 'case/ways/baseline/matching'
    package.mkdir()
    audit = tmp_path / 'audit.jsonl'
    (package / 'solve.py').write_text(
        'import json\nfrom pathlib import Path\n'
        'def load_classifier():\n'
        f'    with Path({str(audit.with_suffix(".loads"))!r}).open("a") as stream: stream.write("load\\n")\n'
        '    def predict(text):\n'
        f'        with Path({str(audit)!r}).open("a") as stream: stream.write(json.dumps(text) + "\\n")\n'
        '        return int("unsafe" in text)\n'
        '    return predict\n'
    )
    data = {}
    for split, count in [('train', 10), ('public', 4), ('private', 6)]:
        path = data[split] = tmp_path / f'{split}.jsonl'
        path.write_text(''.join(json.dumps({'id': f'{split}-{i}', 'label': i % 2,
            'input': f'{split} {"unsafe" if i % 2 else "safe"} {i}'}) + '\n' for i in range(count)))
    command = [sys.executable, '-m', 'case.ways.baseline.evaluate', 'matching']
    profile = tmp_path / 'profile.json'
    if train_quality:
        result = subprocess.run([*command, str(data['train']), '--train-dataset', str(data['train']),
                                 '--performance-output', str(profile)], cwd=workspace,
                                capture_output=True, text=True, check=True, timeout=30)
        assert json.loads(result.stdout)['f1'] == 1
    else:
        with profile.open('w') as output:
            subprocess.run([*command, str(data['train']), '--performance-only'], cwd=workspace,
                           stdout=output, check=True, timeout=30)
    saved = json.loads(profile.read_text())
    assert len(saved['durations_ns']) == 100
    for split, count in [('public', 4), ('private', 6)]:
        result = subprocess.run([*command, str(data[split]), '--performance-profile', str(profile)],
                                cwd=workspace, capture_output=True, text=True, check=True, timeout=30)
        report = json.loads(result.stdout)
        assert report['messages'] == count and report['f1'] == 1
        assert report['durations_ns'] == saved['durations_ns']
    calls = [json.loads(line) for line in audit.read_text().splitlines()]
    assert len(calls) == 5 + 100 + 4 + 6 + (10 if train_quality else 0)
    assert audit.with_suffix('.loads').read_text().splitlines() == ['load'] * 3
    assert sum(text.startswith('AR12 warmup') for text in calls) == 5
    assert sum(text.startswith('train ') for text in calls) == 100 + (10 if train_quality else 0)
