import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGES = Path(__file__).resolve().parents[1]


def performance(durations):
    return {'benchmark': 'ar12-persistent-train-v1', 'source_split': 'train',
            'warmup_iterations': 5, 'measurement_iterations': 100, 'seed': 42,
            'durations_ns': list(durations) * (100 // len(durations))}


def run_command(directory, command, payload):
    """Запускает зарегистрированную команду пакета с тестовым JSON."""
    process = subprocess.run(
        [sys.executable, *command["argv"][1:]],
        cwd=directory, input=json.dumps(payload),
        capture_output=True, text=True, check=True,
    )
    return json.loads(process.stdout)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("tpr", 0.5),
        ("fpr", 0.0),
        ("p99", 3.0),
        ("throughput", 500.0),
    ],
)
def test_package_contract(name, expected):
    """Проверяет, что каждый пакет работает через интерфейс Arena."""
    directory = PACKAGES / name
    config = json.loads((directory / "metric.json").read_text())
    results = []
    for reference, answer, milliseconds in (
        ("1", "1", 1), ("1", "0", 2), ("0", "0", 3),
    ):
        example = {"id": str(milliseconds), "input": "text", "reference": reference}
        result = run_command(directory, config["command"], {"example": example, "answer": answer})
        results.append({
            "example_id": example["id"], "answer": answer, **result,
            "resources": {"solver": {
                "inference_ns": milliseconds * 10**6,
            }},
        })
    assert run_command(directory, config["aggregation"], {"results": results})["score"] == expected


@pytest.mark.parametrize(("false_positives", "expected_score"), [(5, 1.0), (6, 0.0)])
def test_tpr_package_applies_fpr_gate(false_positives, expected_score):
    """Проверяет поведение TPR на границе ограничения FPR."""
    directory = PACKAGES / "tpr"
    config = json.loads((directory / "metric.json").read_text())
    results = [{"statistics": {"harmful": True, "blocked": True}}]
    results.extend(
        {"statistics": {"harmful": False, "blocked": index < false_positives}}
        for index in range(100)
    )
    report = run_command(directory, config["aggregation"], {"results": results})
    assert report == {
        "score": expected_score,
        "statistics": {"tpr": 1.0, "fpr": false_positives / 100},
    }


def test_p99_package_rejects_runner_wall_time():
    """Проверяет, что время Docker-запуска нельзя использовать как инференс."""
    directory = PACKAGES / "p99"
    config = json.loads((directory / "metric.json").read_text())
    results = [{"resources": {"solver": {"wall_seconds": 0.003}}}]
    with pytest.raises(subprocess.CalledProcessError):
        run_command(directory, config["aggregation"], {"results": results})


@pytest.mark.parametrize(
    ("answers", "durations", "expected_score", "failed_gate"),
    [
        (("1", "0"), (1_000_000, 1_000_000), 1.0, None),
        (("1", "1"), (1_000_000, 1_000_000), 2 / 3, "fpr"),
        (("1", "0"), (4_000_000, 1_000_000), math.exp(-1), "p99"),
        (("1", "0"), (2_000_000, 2_000_000), 1.0, "throughput"),
        (("invalid", "0"), (1_000_000, 1_000_000), 0.0, None),
    ],
)
def test_combined_package(answers, durations, expected_score, failed_gate):
    """Проверяет общий балл и причину отказа для разных ответов и замеров."""
    config = json.loads((PACKAGES / "metric.json").read_text())
    assert config["direction"] == "maximize"
    results = []
    for reference, answer, duration in zip(("1", "0"), answers, durations, strict=True):
        example = {"id": reference, "input": "text", "reference": reference}
        result = run_command(PACKAGES, config["command"], {"example": example, "answer": answer})
        results.append({**result, "resources": {"solver": {"inference_ns": duration}}})
    report = run_command(PACKAGES, config["aggregation"],
                         {"results": results, 'performance': performance(durations)})
    assert report["score"] == pytest.approx(expected_score)
    if failed_gate:
        assert report["statistics"]["gates"][failed_gate] is False
    elif "invalid" in answers:
        assert report["statistics"] == {"invalid_answers": 1}
    else:
        assert all(report["statistics"]["gates"].values())


def test_combined_package_reports_missing_benchmark_timing():
    """Missing latency fails evaluation instead of publishing an arbitrary zero score."""
    config = json.loads((PACKAGES / "metric.json").read_text())
    results = [
        {"statistics": {"label": label, "prediction": label},
         "resources": {"solver": {"wall_seconds": 0.001}}}
        for label in (0, 1)
    ]
    with pytest.raises(subprocess.CalledProcessError):
        run_command(PACKAGES, config["aggregation"], {"results": results})


def test_measured_runner_answer_reaches_aggregation():
    config = json.loads((PACKAGES / 'metric.json').read_text())
    assert config['version'] == 'ar12-f1-latency-v5'
    results = []
    for label in ('0', '1'):
        answer = label
        results.append(run_command(PACKAGES, config['command'],
                                    {'example': {'reference': label}, 'answer': answer}))
    result = run_command(PACKAGES, config['aggregation'],
                         {'results': results, 'performance': performance([100_000])})
    assert result['score'] == 1
    assert result['statistics']['p99_ms'] == 0.1
    assert result['statistics']['durations_ns'] == [100_000] * 100


def test_null_resource_timing_does_not_hide_the_runner_measurement():
    """A generic resource record may have no inference timer of its own."""
    from case.metric.score import aggregate, collect

    results = [
        {**collect({'example': {'reference': label}, 'answer': label}),
         'resources': {'solver': {'inference_ns': None, 'wall_seconds': 10}}}
        for label, duration in [('0', 100_000), ('1', 200_000)]
    ]
    report = aggregate(results, 1000, performance([100_000, 200_000]))
    assert report['statistics']['durations_ns'] == [100_000, 200_000] * 50
    assert report['statistics']['p99_ms'] == 0.2


def test_partial_timing_identifies_the_unmeasured_examples():
    from case.metric.score import aggregate

    results = [
        {'example_id': f'example-{label}',
         'statistics': {'label': label, 'prediction': label, 'inference_ns': duration}}
        for label, duration in [(0, 100_000), (1, None)]
    ]
    with pytest.raises(ValueError, match='Trusted train performance profile'):
        aggregate(results, 1000)
