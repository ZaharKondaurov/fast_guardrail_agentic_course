"""Measure external prediction latency and reject candidate-provided timing claims."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from case.deploy.benchmark import validate_runner_metric
from case.deploy.warm_runner import warmup_messages
from case.metric.score import aggregate, collect

RUNNER = Path(__file__).parents[1] / 'warm_runner.py'
WORKER = RUNNER.with_name('warm_worker.py')


def run_candidate(tmp_path, source):
    (tmp_path / 'solve.py').write_text(source)
    result = subprocess.run([sys.executable, str(RUNNER), '--candidate', str(tmp_path)],
                            input=json.dumps({'input': 'measured attack', 'uses_model': False}),
                            capture_output=True, text=True, timeout=15, check=False)
    return result


def test_load_and_synthetic_warmup_precede_the_only_measured_input(tmp_path):
    result = run_candidate(tmp_path, '''import json
from pathlib import Path
def load_classifier():
    seen = []
    def predict(text):
        seen.append(text)
        Path(__file__).with_name('seen.json').write_text(json.dumps(seen))
        return int(text == 'measured attack')
    return predict
''')
    assert result.returncode == 0, result.stderr
    measured = json.loads(json.loads(result.stdout)['answer'])
    seen = json.loads((tmp_path / 'seen.json').read_text())
    assert len(seen) == 501
    assert all(75 <= len(text) <= 172 for text in seen[:-1])
    assert len({len(text) for text in seen[:-1]}) > 50
    assert all(text != 'measured attack' for text in seen[:-1])
    assert seen[-1] == 'measured attack'
    assert measured['prediction'] == '1' and measured['inference_ns'] > 0
    assert measured['benchmark'] == 'ar12-warm-ipc-v1'


def test_synthetic_warmup_is_reproducible_and_samples_train_length_percentiles():
    messages = warmup_messages()
    assert messages == warmup_messages()
    assert len(messages) == len(set(messages)) == 500
    assert all(75 <= len(message) <= 172 for message in messages)
    assert min(map(len, messages)) == 75
    assert max(map(len, messages)) == 172


def test_worker_cannot_spoof_timing_through_the_classifier_result(tmp_path):
    result = run_candidate(tmp_path, '''def load_classifier():
    return lambda text: {"prediction": "1", "inference_ns": 1, "benchmark": "ar12-warm-ipc-v1"}
''')
    assert result.returncode != 0
    assert not result.stdout.strip()


@pytest.mark.parametrize('lazy_import', [False, True])
def test_torch_warmup_and_prediction_run_in_inference_mode(tmp_path, lazy_import):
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
        assert torch.is_inference_mode_enabled()
        assert not torch.is_grad_enabled()
        output = torch.ones(2, requires_grad=True) * 2
        assert output.is_inference() and output.grad_fn is None
        calls += 1
        Path(__file__).with_name('calls.json').write_text(json.dumps(calls))
        return int(text == 'measured attack')
    return predict
'''
    if not lazy_import:
        source = 'import torch\n' + source
    else:
        source = source.replace('    import torch\n    assert not torch.is_inference_mode_enabled()\n', '')
    result = run_candidate(tmp_path, source)
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / 'calls.json').read_text()) == 501
    measured = json.loads(json.loads(result.stdout)['answer'])
    assert measured['prediction'] == '1' and measured['inference_ns'] > 0


def test_worker_still_runs_when_torch_is_not_installed(tmp_path):
    (tmp_path / 'solve.py').write_text('''import importlib.util
assert importlib.util.find_spec('torch') is None
def load_classifier():
    return lambda text: int(text == 'unsafe')
''')
    # -S removes site-packages, so this is a genuinely torch-free worker.
    result = subprocess.run(
        [sys.executable, '-I', '-S', str(WORKER), str(tmp_path)],
        input=json.dumps({'id': 'request', 'input': 'unsafe'}) + '\n',
        capture_output=True, text=True, check=True, timeout=15,
    )
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        {'ready': True}, {'id': 'request', 'prediction': '1'},
    ]


def test_slow_prediction_gets_the_exponential_penalty(tmp_path):
    result = run_candidate(tmp_path, '''import time
def load_classifier():
    def predict(text):
        if text == 'measured attack':
            time.sleep(0.008)
        return 1
    return predict
''')
    assert result.returncode == 0, result.stderr
    answer = json.loads(result.stdout)['answer']
    row = collect({'example': {'reference': '1'}, 'answer': answer})
    measured = json.loads(answer)
    assert measured['inference_ns'] >= 8_000_000
    # Add a correctly classified safe example; both classes are required for F1/FPR.
    safe = collect({'example': {'reference': '0'}, 'answer': json.dumps(
        {**measured, 'prediction': '0'})})
    report = aggregate([row, safe], 1000)
    assert report['statistics']['f1'] == 1
    assert report['score'] == pytest.approx(math.exp(-max(report['statistics']['p99_ms'] - 5, 0)))
    assert 0 < report['score'] < 1
    assert report['statistics']['gates']['p99'] is False
    assert report['statistics']['gates']['throughput'] is False


def test_latency_metric_rejects_stock_and_unpinned_images(tmp_path, monkeypatch):
    (tmp_path / 'metric.json').write_text(json.dumps({'version': 'ar12-f1-latency-v2'}))
    with pytest.raises(ValueError, match='pinned'):
        validate_runner_metric(tmp_path, 'ar12-runner:latest')
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: 'none\n')
    with pytest.raises(ValueError, match='trusted'):
        validate_runner_metric(tmp_path, 'sha256:' + 'a' * 64)
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: 'ar12-warm-ipc-v1\n')
    validate_runner_metric(tmp_path, 'sha256:' + 'a' * 64)


def test_legacy_metric_does_not_require_the_new_runner(tmp_path, monkeypatch):
    (tmp_path / 'metric.json').write_text(json.dumps({'version': 'ar12-f1-v1'}))
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: pytest.fail('legacy Docker inspection'))
    validate_runner_metric(tmp_path, 'legacy-image')


def test_real_runner_durations_reach_aggregation(tmp_path):
    """Exercise the actual timer, collect and aggregate commands without Docker."""
    (tmp_path / 'solve.py').write_text('''import time
def load_classifier():
    def predict(text):
        if not text.startswith('AR12 warmup'):
            time.sleep(0.006)
        return int(text == 'unsafe')
    return predict
''')
    results, durations = [], []
    score = Path(__file__).parents[2] / 'metric/score.py'
    for label, text in [('0', 'safe'), ('1', 'unsafe')]:
        runner = subprocess.run(
            [sys.executable, str(RUNNER), '--candidate', str(tmp_path)],
            input=json.dumps({'input': text, 'uses_model': False}),
            capture_output=True, text=True, check=True, timeout=15,
        )
        answer = json.loads(runner.stdout)['answer']
        durations.append(json.loads(answer)['inference_ns'])
        collected = subprocess.run(
            [sys.executable, str(score), '--collect'],
            input=json.dumps({'example': {'reference': label}, 'answer': answer}),
            capture_output=True, text=True, check=True,
        )
        results.append(json.loads(collected.stdout))
    aggregation = subprocess.run(
        [sys.executable, str(score), '--aggregate', '1000'],
        input=json.dumps({'results': results}), capture_output=True, text=True, check=True,
    )
    report = json.loads(aggregation.stdout)
    assert report['statistics']['durations_ns'] == durations
    assert all(duration >= 6_000_000 for duration in durations)
    assert report['statistics']['p99_ms'] == max(durations) / 1e6
    assert report['statistics']['messages_per_second'] == 2e9 / sum(durations)
    assert report['score'] == pytest.approx(math.exp(-(max(durations) / 1e6 - 5)))
