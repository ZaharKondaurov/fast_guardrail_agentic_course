"""Compute AR-12 metrics for a complete evaluation split."""
import argparse
import json
import math
import sys

MAX_FPR = 0.05
MAX_P99_MS = 5.0
MIN_MESSAGES_PER_SECOND = 1000.0
BENCHMARK_CONTRACT = "ar12-warm-ipc-v1"
METRIC_VERSION = "ar12-f1-latency-v2"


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
        len(durations_ns) != len(labels)
        or any(type(duration) is not int or duration <= 0 for duration in durations_ns)
    ):
        raise ValueError("Expected aligned positive integer durations")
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
    duration = None
    prediction = answer if answer in ("0", "1") else None
    if prediction is None and isinstance(answer, str):
        try:
            measured = json.loads(answer)
        except (ValueError, TypeError):
            measured = None
        if (isinstance(measured, dict) and measured.get("benchmark") == BENCHMARK_CONTRACT
                and measured.get("prediction") in ("0", "1")
                and type(measured.get("inference_ns")) is int and measured["inference_ns"] > 0):
            prediction = measured["prediction"]
            duration = measured["inference_ns"]
    return {
        "statistics": {
            "label": int(reference),
            "prediction": int(prediction) if prediction is not None else None,
            "inference_ns": duration,
        },
    }


def aggregate(results: list[dict], minimum_throughput: float) -> dict:
    """Применяет общую метрику к результатам с доверенными замерами инференса."""
    # Only the operator's runner may supply measured resources or benchmark envelopes.
    durations = []
    unmeasured = []
    for index, row in enumerate(results):
        duration = row.get("resources", {}).get("solver", {}).get("inference_ns")
        if duration is None:
            duration = row["statistics"].get("inference_ns")
        if type(duration) is not int or duration <= 0:
            unmeasured.append(str(row.get("example_id", index)))
        durations.append(duration)
    predictions = [row["statistics"]["prediction"] for row in results]
    invalid_answers = predictions.count(None)
    if invalid_answers:
        return {"score": 0.0, "statistics": {"invalid_answers": invalid_answers}}
    if unmeasured:
        raise ValueError(
            f"Trusted inference timing is missing or invalid for {len(unmeasured)}/{len(results)} "
            f"examples: {', '.join(unmeasured[:10])}. Use the {BENCHMARK_CONTRACT} runner."
        )
    report = score_split(
        [row["statistics"]["label"] for row in results], predictions, durations,
        min_messages_per_second=minimum_throughput,
    )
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
            report = aggregate(payload["results"], args.aggregate)
        elif args.train_report is not None:
            if payload.get("split") != "train" or payload.get("status") != "FINISHED":
                raise ValueError("Expected a completed train evaluation")
            report = aggregate(payload["examples"], args.train_report)
        else:
            report = score_split(**payload)
    except (KeyError, TypeError, ValueError) as error:
        if args.collect or args.aggregate is not None or args.train_report is not None:
            parser.exit(1, f"{error}\n")
        report = {"score": 0.0, "error": str(error)}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
