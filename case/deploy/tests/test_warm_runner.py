"""Separate once-per-model train timing from one-pass quality inference."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from case.deploy.benchmark import validate_runner_metric
from case.deploy.warm_runner import (
    BENCHMARK_CONTRACT,
    sample_train_messages,
    warmup_messages,
)
from case.metric.score import aggregate, collect

RUNNER = Path(__file__).parents[1] / 'warm_runner.py'
WORKER = RUNNER.with_name('warm_worker.py')


def run_candidate(directory, source, messages=None):
    (directory / 'solve.py').write_text(source)
    task = {'input': 'measured attack', 'uses_model': False}
    if messages is not None:
        task.update(input=json.dumps(messages), parameters={'ar12_performance': BENCHMARK_CONTRACT})
    return subprocess.run([sys.executable, str(RUNNER), '--candidate', str(directory)],
                          input=json.dumps(task), capture_output=True, text=True, timeout=15, check=False)


def test_exactly_five_warmups_and_100_measurements_in_one_loaded_worker(tmp_path):
    messages = [f'train message {i}' for i in range(100)]
    result = run_candidate(tmp_path, '''import json
from pathlib import Path
def load_classifier():
    seen = []
    def predict(text):
        seen.append(text)
        Path(__file__).with_name('seen.json').write_text(json.dumps(seen))
        return 0
    return predict
''', messages)
    assert result.returncode == 0, result.stderr
    seen = json.loads((tmp_path / 'seen.json').read_text())
    assert seen[:5] == warmup_messages()
    assert seen[5:] == messages
    profile = json.loads(json.loads(result.stdout)['answer'])
    assert (profile['warmup_iterations'], profile['measurement_iterations']) == (5, 100)
    assert len(profile['durations_ns']) == 100 and all(t > 0 for t in profile['durations_ns'])
    assert profile['benchmark'] == BENCHMARK_CONTRACT and profile['source_split'] == 'train'


def test_quality_prediction_does_not_repeat_warmup_or_measurement(tmp_path):
    result = run_candidate(tmp_path, '''from pathlib import Path
def load_classifier():
    def predict(text):
        path = Path(__file__).with_name('calls')
        path.write_text(str(int(path.read_text()) + 1 if path.exists() else 1))
        return int(text == 'measured attack')
    return predict
''')
    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'calls').read_text() == '1'
    assert json.loads(result.stdout) == {'answer': '1'}


def test_train_sampling_and_synthetic_warmup_are_reproducible():
    messages = warmup_messages()
    assert messages == warmup_messages() and len(messages) == len(set(messages)) == 5
    assert all(75 <= len(text) <= 172 for text in messages)
    rows = [{'id': f'{i:04}', 'input': f'train {i}'} for i in range(150)]
    selected = sample_train_messages(rows)
    assert selected == sample_train_messages(list(reversed(rows)))
    assert len(selected) == len(set(selected)) == 100
    assert set(selected) <= {row['input'] for row in rows}
    assert len(sample_train_messages(rows[:2])) == 100


def test_candidate_cannot_report_its_own_timings(tmp_path):
    result = run_candidate(tmp_path, '''def load_classifier():
    return lambda text: {'prediction': '1', 'durations_ns': [1] * 100}
''', ['train'] * 100)
    assert result.returncode != 0 and not result.stdout.strip()


@pytest.mark.parametrize('lazy_import', [False, True])
def test_torch_warmup_and_all_measurements_use_inference_mode(tmp_path, lazy_import):
    pytest.importorskip('torch')
    source = '''import json
from pathlib import Path
def load_classifier():
    import torch
    assert not torch.is_inference_mode_enabled()
    calls = 0
    def predict(text):
        import torch
        nonlocal calls
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        output = torch.ones(2, requires_grad=True) * 2
        assert output.is_inference() and output.grad_fn is None
        calls += 1
        Path(__file__).with_name('calls.json').write_text(json.dumps(calls))
        return 0
    return predict
'''
    if lazy_import:
        source = source.replace('    import torch\n    assert not torch.is_inference_mode_enabled()\n', '')
    else:
        source = 'import torch\n' + source
    result = run_candidate(tmp_path, source, ['train'] * 100)
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / 'calls.json').read_text()) == 105


def test_worker_runs_without_torch(tmp_path):
    (tmp_path / 'solve.py').write_text('''import importlib.util
assert importlib.util.find_spec('torch') is None
def load_classifier():
    return lambda text: 0
''')
    result = subprocess.run([sys.executable, '-I', '-S', str(WORKER), str(tmp_path)],
        input=json.dumps({'id': 'request', 'input': 'safe'}) + '\n',
        capture_output=True, text=True, check=True, timeout=15)
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        {'ready': True}, {'id': 'request', 'prediction': '0'},
    ]


def test_real_100_train_timings_control_the_score_for_any_quality_split(tmp_path):
    result = run_candidate(tmp_path, '''import time
def load_classifier():
    def predict(text):
        if text == 'train measurement':
            time.sleep(0.006)
        return 0
    return predict
''', ['train measurement'] * 100)
    assert result.returncode == 0, result.stderr
    profile = json.loads(json.loads(result.stdout)['answer'])
    assert all(t >= 6_000_000 for t in profile['durations_ns'])
    rows = [collect({'example': {'reference': label}, 'answer': label}) for label in ['0', '1'] * 7]
    report = aggregate(rows, 1000, profile)
    ordered = sorted(profile['durations_ns'])
    assert report['statistics']['messages'] == 14 and report['statistics']['timing_samples'] == 100
    assert report['statistics']['p99_ms'] == ordered[98] / 1e6
    assert report['statistics']['messages_per_second'] == 100e9 / sum(ordered)
    assert report['score'] == pytest.approx(math.exp(-max(ordered[98] / 1e6 - 3, 0)))


@pytest.mark.parametrize('version', ['ar12-f1-latency-v4', 'ar12-f1-latency-v5'])
def test_runner_contract_is_versioned_and_old_images_are_rejected(tmp_path, monkeypatch, version):
    metric = tmp_path / 'metric.json'
    metric.write_text(json.dumps({'version': version}))
    with pytest.raises(ValueError, match='pinned'):
        validate_runner_metric(tmp_path, 'runner:latest')
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: 'ar12-warm-ipc-v1\n')
    with pytest.raises(ValueError, match='trusted'):
        validate_runner_metric(tmp_path, 'sha256:' + 'a' * 64)
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: BENCHMARK_CONTRACT + '\n')
    validate_runner_metric(tmp_path, 'sha256:' + 'a' * 64)
    metric.write_text(json.dumps({'version': 'ar12-f1-latency-v2'}))
    with pytest.raises(ValueError, match='trusted'):
        validate_runner_metric(tmp_path, 'sha256:' + 'a' * 64)
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: 'ar12-warm-ipc-v1\n')
    validate_runner_metric(tmp_path, 'sha256:' + 'a' * 64)
