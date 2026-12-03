"""Compute AR-12 metrics for a complete evaluation split."""
import argparse
import json
import math
import sys

MAX_FPR = 0.05
MAX_P99_MS = 5.0
MIN_MESSAGES_PER_SECOND = 1000.0
BENCHMARK_CONTRACT = "ar12-persistent-train-v1"
METRIC_VERSION = "ar12-f1-latency-v4"


def score_split(
    labels: list[int],
    answers: list[int],
    durations_ns: list[int] | None = None,
    *,
    min_messages_per_second: float | None = None,
) -> dict:
    """Compute the original binary F1 times exp(-max(p99_ms - 5, 0))."""
    if len(labels) != len(answers) or set(labels) != {0, 1}:
        raise ValueError("Expected aligned labels and answers with both classes present")
    if any(type(answer) is not int or answer not in (0, 1) for answer in answers):
        raise ValueError("Expected integer answers 0 or 1")
    if durations_ns is not None and (
        not durations_ns or any(type(duration) is not int or duration <= 0 for duration in durations_ns)
    ):
        raise ValueError("Expected nonempty positive integer durations")
    if durations_ns is None:
        raise ValueError("Trusted inference timing is required to compute the latency-adjusted score")
    if min_messages_per_second is not None and (
        not math.isfinite(min_messages_per_second) or min_messages_per_second <= 0
    ):
        raise ValueError("Minimum throughput must be finite and positive")

    tp = fp = tn = fn = 0
    for label, answer in zip(labels, answers, strict=True):
        blocked = answer == 1
        if label == 1:
            tp += blocked
            fn += not blocked
        else:
            fp += blocked
            tn += not blocked

    recall = tp / (tp + fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn)
    fpr = fp / (fp + tn)
    # Берём ближайший верхний ранг p99, а throughput считаем по сумме времён.
    p99_ms = sorted(durations_ns)[math.ceil(0.99 * len(durations_ns)) - 1] / 1e6
    throughput = len(durations_ns) * 1e9 / sum(durations_ns)
    gates = {
        "fpr": fpr <= MAX_FPR,
        "p99": None if p99_ms is None else p99_ms <= MAX_P99_MS,
        "throughput": (
            None if throughput is None or min_messages_per_second is None
            else throughput >= min_messages_per_second
        ),
    }
    latency_penalty = math.exp(-max(p99_ms - MAX_P99_MS, 0.0))
    return {
        "score": f1 * latency_penalty,
        "f1": f1,
        "messages": len(labels),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "tpr": recall, "fpr": fpr, "recall": recall, "precision": precision,
        "durations_ns": list(durations_ns),
        "timing_samples": len(durations_ns),
        "p99_ms": p99_ms,
        "messages_per_second": throughput,
        "gates": gates,
        "latency_penalty": latency_penalty,
    }


def collect(payload: dict) -> dict:
    """Преобразует ответ и эталон в статистику одного примера для агрегации."""
    reference = payload["example"]["reference"]
    if reference not in ("0", "1"):
        raise ValueError("Expected reference to be a string 0 or 1")
    answer = payload["answer"]
    prediction = answer if answer in ("0", "1") else None
    return {
        "statistics": {
            "label": int(reference),
            "prediction": int(prediction) if prediction is not None else None,
        },
    }


def aggregate(results: list[dict], minimum_throughput: float, performance: dict | None = None) -> dict:
    """Применяет общую метрику к результатам с доверенными замерами инференса."""
    predictions = [row["statistics"]["prediction"] for row in results]
    invalid_answers = predictions.count(None)
    if invalid_answers:
        return {"score": 0.0, "statistics": {"invalid_answers": invalid_answers}}
    if (not isinstance(performance, dict) or performance.get('benchmark') != BENCHMARK_CONTRACT
            or performance.get('source_split') != 'train'
            or type(performance.get('warmup_iterations')) is not int or performance['warmup_iterations'] != 5
            or type(performance.get('measurement_iterations')) is not int
            or performance['measurement_iterations'] != 100
            or type(performance.get('seed')) is not int or performance['seed'] != 42
            or not isinstance(performance.get('durations_ns'), list)
            or len(performance['durations_ns']) != 100):
        raise ValueError('Trusted train performance profile with 5 warmup and 100 measurements is required')
    report = score_split(
        [row["statistics"]["label"] for row in results], predictions, performance['durations_ns'],
        min_messages_per_second=minimum_throughput,
    )
    report['performance'] = performance
    return {"score": report.pop("score"), "statistics": report}


def main() -> None:
    """Выбирает режим сбора, агрегации или прямого расчёта по входному JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", action="store_true", help="Read one Arena example and answer")
    mode.add_argument("--aggregate", type=float, metavar="MIN_THROUGHPUT",
                      help="Aggregate Arena results with a minimum in messages per second")
    mode.add_argument("--train-report", type=float, metavar="MIN_THROUGHPUT",
                      help="Report diagnostics from a completed Arena train result")
    args = parser.parse_args()
    try:
        payload = json.load(sys.stdin)
        if args.collect:
            report = collect(payload)
        elif args.aggregate is not None:
            report = aggregate(payload["results"], args.aggregate, payload.get('performance'))
        elif args.train_report is not None:
            if payload.get("split") != "train" or payload.get("status") != "FINISHED":
                raise ValueError("Expected a completed train evaluation")
            performance = payload.get('aggregation', {}).get('statistics', {}).get('performance')
            report = aggregate(payload["examples"], args.train_report, performance)
        else:
            report = score_split(**payload)
    except (KeyError, TypeError, ValueError) as error:
        if args.collect or args.aggregate is not None or args.train_report is not None:
            parser.exit(1, f"{error}\n")
        report = {"score": 0.0, "error": str(error)}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
