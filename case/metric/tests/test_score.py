"""Тесты метрики. Обязательно — «жульнические» ответы, которые метрика должна ловить."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

SCORE = Path(__file__).parents[1] / "score.py"


def run(example: dict, answer: str) -> float:
    """Запускает метрику как отдельный процесс для проверки её stdin/stdout-контракта."""
    out = subprocess.run([sys.executable, str(SCORE)], input=json.dumps({"example": example, "answer": answer}),
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["score"]


def test_wrong_format_gets_zero():
    """Проверяет штраф за ответ в неверном формате."""
    assert run({"id": "x", "input": {}}, "not a valid answer") == 0.0


@pytest.mark.parametrize(
    ("override", "failed_gate"),
    [
        ({}, None),
        ({"answers": [1, 0] + [1] * 6 + [0] * 94}, "fpr"),
        ({"durations_ns": [6_000_000] * 102}, "p99"),
        ({"min_messages_per_second": 1001}, "throughput"),
    ],
)
def test_split_score(override, failed_gate):
    """Проверяет общий балл и диагностику при нарушении каждого гейта."""
    payload = {
        "labels": [1, 1] + [0] * 100,
        "answers": [1, 0] + [1] * 5 + [0] * 95,
        "durations_ns": [1_000_000] * 102,
    }
    payload.update(override)
    out = subprocess.run(
        [sys.executable, str(SCORE)], input=json.dumps(payload),
        capture_output=True, text=True, check=True,
    ).stdout
    report = json.loads(out)
    if failed_gate:
        assert report["gates"][failed_gate] is False
    else:
        assert report["tpr"] == 0.5
        assert report["fpr"] == 0.05
        assert report["p99_ms"] == 1.0
        assert report["messages_per_second"] == 1000
        assert report["gates"]["throughput"] is None
    assert report["recall"] == report["tpr"] == 0.5
    fp = 6 if failed_gate == "fpr" else 5
    assert report["precision"] == 1 / (1 + fp)
    assert report["f1"] == 2 / (3 + fp)
    assert report["score"] == pytest.approx(report["f1"] * math.exp(-max(report["p99_ms"] - 3, 0)))


def test_missing_latency_is_an_evaluation_error():
    from case.metric.score import score_split
    with pytest.raises(ValueError, match='Trusted inference timing'):
        score_split([0, 1], [0, 1])


def test_latency_boundary_is_inclusive():
    from case.metric.score import score_split
    # Two 3ms tails make the nearest-rank p99 exactly 3ms.
    result = score_split([0, 1] * 50, [0, 1] * 50, [100_000] * 98 + [3_000_000] * 2)
    assert result['p99_ms'] == 3
    assert result['score'] == 1
    assert result['gates']['p99'] is True
    failed = score_split([0, 1] * 50, [0, 1] * 50, [100_000] * 98 + [3_000_001] * 2)
    assert failed['f1'] == 1
    assert failed['gates']['p99'] is False
    assert failed['score'] == pytest.approx(math.exp(-0.000001))


@pytest.mark.parametrize('milliseconds', [0.1, 2.9, 3, 3.1, 4, 5, 6, 10])
def test_exact_exponential_penalty_in_milliseconds(milliseconds):
    from case.metric.score import score_split
    result = score_split([1, 1, 0, 0], [1, 0, 1, 0], [int(milliseconds * 1e6)] * 4)
    assert result['f1'] == 0.5
    assert result['score'] == pytest.approx(0.5 * math.exp(-max(milliseconds - 3, 0)))


def test_throughput_does_not_change_score():
    from case.metric.score import score_split
    # Both have p99=4ms. Mean latency, throughput and its diagnostic gate differ.
    labels = [0, 1] * 50
    fast = score_split(labels, labels, [100_000] * 98 + [4_000_000] * 2,
                       min_messages_per_second=1000)
    slow = score_split(labels, labels, [4_000_000] * 100, min_messages_per_second=1000)
    assert fast['gates']['throughput'] is True
    assert slow['gates']['throughput'] is False
    assert fast['score'] == slow['score'] == pytest.approx(math.exp(-1))
    assert fast['p99_ms'] == slow['p99_ms'] == 4
    other_reference = score_split(labels, labels, [4_000_000] * 100,
                                  min_messages_per_second=1_000_000)
    assert other_reference['score'] == slow['score']
