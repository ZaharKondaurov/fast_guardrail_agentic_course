"""AR-12 public/private service with full local diagnostics and Arena's score-only APIs."""

from dataclasses import replace

from evaluator import service as arena_service
from evaluator.service import Settings

from case.deploy.upload_limits import MAX_BODY_BYTES
from case.evaluation._adapter import adapt_factory
from case.evaluation.metrics import aggregate_report
from case.evaluation.performance import read_profile
from case.evaluation.sessions import closed_session, session_predict

__all__ = ['Settings', 'create_app']

CHANGES = (
    ('    def measure_candidate(', '    @closed_session(metric, solve)\n    def measure_candidate('),
    ('solved = solve(Path(candidate["path"]), example.input)',
     'solved = session_predict(solve, Path(candidate["path"]), example.input)'),
    ('            search_admission = None\n',
     ('            try:\n'
      '                for item in submission.candidates:\n'
      '                    read_profile(metric, settings, item.digest())\n'
      '            except (OSError, ValueError, TypeError):\n'
      '                raise HTTPException(422, "A completed train performance profile is required") from None\n'
      '            search_admission = None\n')),
    ('            "score": candidate_score,\n',
     ('            "score": candidate_score,\n'
      '            **({"statistics": aggregation["statistics"]} if "statistics" in aggregation else {}),\n')),
    ('candidate_score = aggregate_results(', 'report = aggregate_report('),
    ('metric, details, model_access=access, usage=judge_usage,',
     ('metric, details, model_access=access, usage=judge_usage, '
      'performance=read_profile(metric, settings, candidate["digest"]),')),
    ('aggregation.update({"status": "complete", "score": candidate_score})',
     'aggregation.update(status="complete", **report)'),
    ('if key not in {"candidate_id", "digest"}',
     'if key not in {"candidate_id", "digest", "statistics"}'),
)


def create_app(settings: Settings, solve=None, complete=None):
    if settings.max_body_bytes is None:
        settings = replace(settings, max_body_bytes=MAX_BODY_BYTES)
    factory = adapt_factory(arena_service.create_app, CHANGES, module=__name__,
                            bindings={'aggregate_report': aggregate_report, 'read_profile': read_profile,
                                      'closed_session': closed_session, 'session_predict': session_predict})
    return factory(settings, solve=solve, complete=complete)
