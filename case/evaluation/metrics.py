"""AR-12 aggregation diagnostics, built on Arena's existing validated command runner."""

from typing import Any

from evaluator.contracts import Metric
from evaluator.metrics import MetricModelAccess, _run_command
from evaluator.metrics import aggregate_results as scalar_aggregate


def aggregate_report(metric: Metric, results: list[dict[str, Any]], *,
                     model_access: MetricModelAccess | None = None,
                     usage: dict[str, int] | None = None,
                     performance: dict | None = None) -> dict[str, Any]:
    """Preserve the score and diagnostics from the same single aggregator invocation."""
    if not results:
        raise ValueError('results must not be empty')
    if metric.aggregation is None:
        return {'score': scalar_aggregate(metric, results, model_access=model_access, usage=usage)}
    payload: dict[str, Any] = {'results': results}
    if performance is not None:
        payload['performance'] = performance
    return _run_command(metric.aggregation, payload, model_access=model_access, usage=usage)


def aggregate_results(metric: Metric, results: list[dict[str, Any]], *,
                      model_access: MetricModelAccess | None = None,
                      usage: dict[str, int] | None = None) -> float:
    return aggregate_report(metric, results, model_access=model_access, usage=usage)['score']
