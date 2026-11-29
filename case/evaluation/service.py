"""AR-12 public/private service with full local diagnostics and Arena's score-only APIs."""

from evaluator import service as arena_service
from evaluator.service import Settings

from case.evaluation._adapter import adapt_factory
from case.evaluation.metrics import aggregate_report

__all__ = ['Settings', 'create_app']

CHANGES = (
    ('            "score": candidate_score,\n',
     ('            "score": candidate_score,\n'
      '            **({"statistics": aggregation["statistics"]} if "statistics" in aggregation else {}),\n')),
    ('candidate_score = aggregate_results(', 'report = aggregate_report('),
    ('aggregation.update({"status": "complete", "score": candidate_score})',
     'aggregation.update(status="complete", **report)'),
    ('if key not in {"candidate_id", "digest"}',
     'if key not in {"candidate_id", "digest", "statistics"}'),
)


def create_app(settings: Settings, solve=None, complete=None):
    factory = adapt_factory(arena_service.create_app, CHANGES, module=__name__,
                            bindings={'aggregate_report': aggregate_report})
    return factory(settings, solve=solve, complete=complete)
