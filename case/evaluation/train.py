"""AR-12 train service retaining aggregate diagnostics in open evaluation records."""

from evaluator import train as arena_train
from evaluator.train import TrainSettings

from case.evaluation._adapter import adapt_factory
from case.evaluation.metrics import aggregate_report

__all__ = ['TrainSettings', 'create_app']

CHANGES = (
    ('score = aggregate_results(', 'report = aggregate_report('),
    ('aggregation.update(status="complete", score=score)',
     'aggregation.update(status="complete", **report)'),
    ('record["metrics"]["score"] = score', 'record["metrics"]["score"] = report["score"]'),
)


def create_app(configuration: TrainSettings, solve=None, complete=None):
    factory = adapt_factory(arena_train.create_app, CHANGES, module=__name__,
                            bindings={'aggregate_report': aggregate_report})
    return factory(configuration, solve=solve, complete=complete)
