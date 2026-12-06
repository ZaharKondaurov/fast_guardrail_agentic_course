"""Evaluate an AR-12 baseline on labeled JSONL."""

import argparse
import json
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns

from ...metric import score as scoring
from ...metric.score import score_split


def evaluate_dataset(dataset, predict, min_messages_per_second):
    """Прогревает классификатор и считает качество и скорость на размеченном наборе."""
    with dataset.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    for row in rows[:100]:
        predict(row["input"])

    answers = []
    timings = []
    for row in rows:
        start = perf_counter_ns()
        answer = predict(row["input"])
        timings.append(perf_counter_ns() - start)
        answers.append(answer)

    return score_split(
        [row["label"] for row in rows], answers, timings,
        min_messages_per_second=min_messages_per_second,
    )


def main():
    """Загружает выбранный бейзлайн и выводит метрики локальной оценки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=("matching", "boosting", "transformer"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--min-messages-per-second", type=float, default=1000)
    parser.add_argument('--performance-only', action='store_true', help='Treat dataset as train and measure only 5+100 calls')
    parser.add_argument('--performance-output', type=Path, help='Save the measured train profile for other splits')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--performance-profile', type=Path, help='Reuse this model train timing profile')
    group.add_argument('--train-dataset', type=Path, help='Measure performance on this train before scoring quality')
    args = parser.parse_args()
    try:
        version = getattr(scoring, 'METRIC_VERSION', None)
        if version in {'ar12-f1-latency-v3', 'ar12-f1-latency-v4', 'ar12-f1-latency-v5'}:
            from ...deploy import warm_runner
            from ...deploy import warm_runner_once as once

            helpers = once if version == 'ar12-f1-latency-v3' else warm_runner
            candidate = Path(__file__).parent / args.candidate
            train_messages = None
            fingerprint = None
            if args.performance_only or args.train_dataset:
                source = args.dataset if args.performance_only else args.train_dataset
                rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
                fingerprint = helpers.model_fingerprint(candidate)
                train_messages = helpers.sample_train_messages(rows)
                profile = None
            elif args.performance_profile:
                profile = json.loads(args.performance_profile.read_text())
                if (profile.get('candidate_fingerprint') != helpers.model_fingerprint(candidate)
                        or profile.get('benchmark') != helpers.BENCHMARK_CONTRACT):
                    raise ValueError('Performance profile belongs to a different candidate package')
            else:
                raise ValueError('Provide --train-dataset or a saved --performance-profile for this model')
            if args.train_dataset and args.train_dataset.resolve() != args.dataset.resolve():
                raise ValueError('Measure on the train split itself, then reuse --performance-profile on other splits')
            rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
            if version == 'ar12-f1-latency-v3' and train_messages is not None:
                profile = helpers.measure_performance(train_messages, candidate)
            answers = []
            if not args.performance_only or version in {'ar12-f1-latency-v4', 'ar12-f1-latency-v5'}:
                with helpers.WarmedClassifier(candidate, warmup=False) as classifier:
                    if version in {'ar12-f1-latency-v4', 'ar12-f1-latency-v5'} and train_messages is not None:
                        profile = warm_runner.measure_loaded(classifier, train_messages)
                    if not args.performance_only:
                        answers = [classifier.predict(row['input'])[0] for row in rows]
            assert profile is not None
            if train_messages is not None:
                profile['candidate_fingerprint'] = fingerprint
            if args.performance_output:
                args.performance_output.write_text(json.dumps(profile, indent=2) + '\n')
            if args.performance_only:
                print(json.dumps(profile, indent=2))
                return
            report = scoring.aggregate([
                {'statistics': {'label': row['label'], 'prediction': answer}}
                for row, answer in zip(rows, answers, strict=True)
            ], args.min_messages_per_second, profile)
            report = {'score': report['score'], **report['statistics'], 'benchmark': profile['benchmark']}
        elif version == 'ar12-f1-latency-v2':
            from ...deploy.warm_runner_legacy import WarmedClassifier
            with args.dataset.open(encoding='utf-8') as source:
                rows = [json.loads(line) for line in source if line.strip()]
            with WarmedClassifier(Path(__file__).parent / args.candidate) as classifier:
                measured = [classifier.predict(row['input']) for row in rows]
            report = score_split([row['label'] for row in rows], [p for p, _ in measured],
                                 [t for _, t in measured], min_messages_per_second=args.min_messages_per_second)
            report['benchmark'] = 'ar12-warm-ipc-v1'
        else:
            solver = import_module(f".{args.candidate}.solve", package=__package__)
            report = evaluate_dataset(
                args.dataset, solver.load_classifier(), args.min_messages_per_second,
            )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
