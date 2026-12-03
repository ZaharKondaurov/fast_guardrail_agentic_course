"""AR-12 train service retaining aggregate diagnostics in open evaluation records."""

from dataclasses import replace

from evaluator import train as arena_train
from evaluator.train import TrainSettings

from case.deploy.upload_limits import MAX_BODY_BYTES
from case.evaluation._adapter import adapt_factory
from case.evaluation.metrics import aggregate_report
from case.evaluation.performance import ensure_profile
from case.evaluation.sessions import session_predict, train_session

__all__ = ['TrainSettings', 'create_app']

CHANGES = (
    ('    def evaluate(record:', '    @train_session(metric, runner)\n    def evaluate(record:'),
    ('solved = runner(candidate_dir, example.input)',
     'solved = session_predict(runner, candidate_dir, example.input)'),
    (('            answer_dir = root / "answers" / record["params"]["candidate_digest"]\n'
      '            answer_dir.mkdir'),
     ('            performance = ensure_profile(metric, settings, candidate_dir,\n'
      '                record["params"]["candidate_digest"], examples, runner)\n'
      '            if performance is not None:\n'
      '                record["performance"] = performance\n'
      '                persist(record, record_path)\n'
      '            answer_dir = root / "answers" / record["params"]["candidate_digest"]\n'
      '            answer_dir.mkdir')),
    ('score = aggregate_results(', 'report = aggregate_report('),
    ('metric, record["examples"], model_access=model_access, usage=judge_usage,',
     ('metric, record["examples"], model_access=model_access, usage=judge_usage, '
      'performance=record.get("performance"),')),
    ('aggregation.update(status="complete", score=score)',
     'aggregation.update(status="complete", **report)'),
    ('record["metrics"]["score"] = score', 'record["metrics"]["score"] = report["score"]'),
)


def measured_metrics(record):
    result = arena_train._metrics(record)
    performance = record.get('performance')
    if performance and not performance.get('cache_hit'):
        result['solver_seconds'] += performance['wall_seconds']
    return result


def create_app(configuration: TrainSettings, solve=None, complete=None):
    if configuration.evaluation.max_body_bytes is None:
        configuration = replace(configuration, evaluation=replace(
            configuration.evaluation, max_body_bytes=MAX_BODY_BYTES))
    factory = adapt_factory(arena_train.create_app, CHANGES, module=__name__,
                            bindings={'aggregate_report': aggregate_report, 'ensure_profile': ensure_profile,
                                      '_metrics': measured_metrics, 'train_session': train_session,
                                      'session_predict': session_predict})
    return factory(configuration, solve=solve, complete=complete)
