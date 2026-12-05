"""Post-campaign baseline retraining on train and operator-only Docker evaluation on private."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
NAMES = ('matching', 'boosting', 'transformer')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@contextmanager
def session(package, state, image, timeout, *, performance):
    from evaluator.runner import DockerRunner

    from case.deploy.runner_proxy import RunnerBroker, RunnerPolicy
    from case.evaluation.sessions import SessionClient

    with TemporaryDirectory(prefix='ar12-baseline-') as control:
        socket = Path(control) / 'runner.sock'
        policy = RunnerPolicy(state, image, allow_performance=performance, allow_persistent=True)
        with RunnerBroker(socket, policy, 'docker', timeout) as broker:
            thread = threading.Thread(target=broker.serve_forever, daemon=True)
            thread.start()
            previous = os.environ.get('AR12_RUNNER_PROXY')
            os.environ['AR12_RUNNER_PROXY'] = str(socket)
            client = SessionClient(package, DockerRunner(image, timeout=timeout, uses_model=False))
            try:
                yield client
            finally:
                client.close()
                broker.shutdown()
                broker.server_close()
                thread.join(timeout=5)
                if previous is None:
                    os.environ.pop('AR12_RUNNER_PROXY', None)
                else:
                    os.environ['AR12_RUNNER_PROXY'] = previous


def evaluate(campaign, output, names=NAMES):
    from evaluator.client import pack_candidate

    from case.deploy.benchmark import validate_runner_metric
    from case.deploy.freeze_campaign import freeze_campaign
    from case.deploy.warm_runner import BENCHMARK_CONTRACT, sample_train_messages
    from case.evaluation.performance import read_profile, validate

    freeze_campaign(campaign)
    config = load(campaign / 'runtime.json')
    image = (campaign / '.run/runner-image.txt').read_text().strip()
    validate_runner_metric(campaign / 'metric', image)
    metric_config = load(campaign / 'metric/metric.json')
    if metric_config['version'] != 'ar12-f1-latency-v5':
        raise ValueError('This comparison requires the frozen v5 metric')
    spec = importlib.util.spec_from_file_location('comparison_metric', campaign / 'metric/score.py')
    assert spec is not None and spec.loader is not None
    scoring = importlib.util.module_from_spec(spec)
    # Never create bytecode in the frozen metric package.
    previous_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(scoring)
    finally:
        sys.dont_write_bytecode = previous_bytecode
    data = ROOT / config['data_dir']
    train = [json.loads(line) for line in (data / 'evaluation.arena.jsonl').read_text().splitlines() if line.strip()]
    private_path = ROOT / config['closed_source_dir'] / 'ar12.private.jsonl'
    private = [json.loads(line) for line in private_path.read_text().splitlines() if line.strip()]
    manifest = load(output / 'manifest.json')
    manifest.update(state='evaluating', runner_image=image, benchmark=BENCHMARK_CONTRACT,
                    training_dataset_sha256=digest(data / 'train.jsonl'),
                    train_workload_sha256=digest(data / 'evaluation.arena.jsonl'),
                    private_dataset_sha256=digest(private_path), private_rows=len(private),
                    metric_version=metric_config['version'], metric_sha256=digest(campaign / 'metric/score.py'))
    save(output / 'manifest.json', manifest)
    provenance = load(campaign / 'exports' / manifest['original_batch_digest'] / 'results/journal-export.json')
    registered = {row['candidate_id']: row for row in provenance['candidates']}
    os.environ['AR12_PERFORMANCE_DIR'] = str(campaign / '.run/performance')
    settings = SimpleNamespace(runner_image=image, release_id=config['release_id'])
    for name in names:
        candidate = output / 'packages' / name
        candidate_digest = pack_candidate(name, candidate).digest()
        state = output / 'runner-state' / name
        package = state / 'evaluations' / candidate_digest / f'package-{name}' / 'candidate'
        package.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(candidate, package)
        original_digest = registered[name]['digest']
        if manifest['kind'] == 'original_snapshot_operator_control' and candidate_digest != original_digest:
            raise ValueError('The reference package differs from the original registered snapshot')
        identity = {'candidate_digest': candidate_digest, 'runner_image': image,
                    'release_id': config['release_id'], 'benchmark': BENCHMARK_CONTRACT}
        metric = SimpleNamespace(version=metric_config['version'])
        try:
            profile = read_profile(metric, settings, candidate_digest)
            origin = 'existing_campaign_profile_exact_candidate_digest'
        except FileNotFoundError:
            with session(package, state, image, config['runner_timeout_seconds'], performance=True) as client:
                measured = json.loads(client.measure(sample_train_messages(train)).answer)
            profile = validate({**measured, **identity}, identity)
            profile['train_workload_digest'] = hashlib.sha256(json.dumps(train, sort_keys=True).encode()).hexdigest()
            origin = 'new_train_profile_same_workload_and_runner'
        assert profile is not None
        save(output / f'{name}.performance.json', profile)
        results = []
        print(f'{name}: private quality, profile={origin}', flush=True)
        started = monotonic()
        with (
            (output / f'{name}.private-predictions.jsonl').open('w', encoding='utf-8') as receipt,
            session(package, state, image, config['runner_timeout_seconds'], performance=False) as client,
        ):
            for index, row in enumerate(private, 1):
                answer = client.predict(row['input']).answer
                results.append(scoring.collect({'example': {'reference': str(row['label'])}, 'answer': answer}))
                receipt.write(json.dumps({'id': row['id'], 'answer': answer}) + '\n')
                if index % 500 == 0:
                    print(f'{name}: {index}/{len(private)}', flush=True)
        report = scoring.aggregate(results, float(metric_config['aggregation']['argv'][-1]), profile)
        save(output / f'{name}.private.json', report)
        manifest['candidates'][name].update(
            state='complete', candidate_digest=candidate_digest, original_candidate_digest=original_digest,
            reproduces_original_snapshot=candidate_digest == original_digest,
            profile_origin=origin, evaluation_seconds=monotonic() - started,
            score=report['score'], statistics=report['statistics'],
        )
        save(output / 'manifest.json', manifest)
        print(f'{name}: score={report["score"]:.6f}, F1={report["statistics"]["f1"]:.6f}, '
              f'p99={report["statistics"]["p99_ms"]:.6f}ms', flush=True)
    manifest.update(state='complete', finished_at=datetime.now(UTC).isoformat())
    save(output / 'manifest.json', manifest)


def reference_control(campaign, output, names):
    """Keep exact original-profile controls separate when serialization changes a retrained digest."""
    control = output / ('original-' + '-'.join(names) + '-control')
    if not control.exists():
        control.mkdir()
        (control / 'packages').mkdir()
        for name in names:
            shutil.copytree(campaign / '.run/candidates' / name, control / 'packages' / name)
        source = load(output / 'manifest.json')
        record = {key: source[key] for key in ('campaign', 'original_batch_digest', 'seed', 'inputs')}
        record.update(kind='original_snapshot_operator_control', state='materialized',
                      candidates={name: {'state': 'materialized_original_snapshot'} for name in names})
        save(control / 'manifest.json', record)
    if load(control / 'manifest.json')['state'] != 'complete':
        env = {**os.environ, 'PYTHONPATH': str(ROOT / 'arena')}
        subprocess.run([ROOT / 'arena/.venv/bin/python', '-m', 'case.deploy.baseline_private',
                        '--campaign', str(campaign), '--evaluate-only', str(control),
                        '--candidate', *names], cwd=ROOT, env=env, check=True)
    manifest = load(output / 'manifest.json')
    manifest['original_snapshot_control'] = str(control.relative_to(output))
    save(output / 'manifest.json', manifest)
    return control


def comparison(campaign, output):
    """Export aggregate evidence for exact campaign snapshots and the separately retrained models."""
    manifest = load(output / 'manifest.json')
    if manifest['state'] != 'complete':
        raise ValueError('The baseline comparison is not complete')
    control = (load(output / manifest['original_snapshot_control'] / 'manifest.json')
               if manifest.get('original_snapshot_control') else None)
    metric_fields = ('f1', 'tp', 'fp', 'tn', 'fn', 'precision', 'recall', 'tpr', 'fpr',
                     'p99_ms', 'messages_per_second', 'latency_penalty')

    def summary(entry):
        return {key: entry[key] for key in ('candidate_digest', 'reproduces_original_snapshot', 'profile_origin', 'score')} | {
            key: entry['statistics'][key] for key in metric_fields}

    baselines = {}
    for name, retrained in manifest['candidates'].items():
        reference = retrained if retrained['reproduces_original_snapshot'] else control['candidates'][name]
        if not reference['reproduces_original_snapshot']:
            raise ValueError('The comparison requires exact registered baseline snapshots')
        reference_dir = output if reference is retrained else output / manifest['original_snapshot_control']
        baselines[name] = {
            'campaign_snapshot': summary(reference), 'retrained': summary(retrained),
            'trained_file_sha256': retrained['file_sha256'],
            'private_predictions_sha256': digest(reference_dir / f'{name}.private-predictions.jsonl'),
            'retrained_private_predictions_sha256': digest(output / f'{name}.private-predictions.jsonl'),
        }
    final = load(campaign / 'exports' / manifest['original_batch_digest'] / 'final-evaluation.json')
    winner = next(entry for entry in final['scores'] if entry['candidate_id'] == final['winners'][0])
    report = {
        'schema_version': 1, 'state': 'complete', 'kind': 'post_campaign_operator_comparison',
        'campaign': manifest['campaign'], 'original_batch_digest': manifest['original_batch_digest'],
        'source_run': str(output.relative_to(ROOT)), 'started_at': manifest['started_at'],
        'finished_at': max(manifest['finished_at'], control['finished_at'] if control else ''),
        'training': {'split': 'train', 'seed': manifest['seed'], 'rows': manifest['inputs']['train']['rows'],
                     'sha256': manifest['training_dataset_sha256'], 'threads': 1,
                     'private_used_for_training_or_calibration': False},
        'evaluation': {'split': 'private', 'rows': manifest['private_rows'],
                       'sha256': manifest['private_dataset_sha256']},
        'performance': {'benchmark': manifest['benchmark'], 'runner_image': manifest['runner_image'],
                        'train_workload_sha256': manifest['train_workload_sha256'],
                        'warmup_iterations': 5, 'measurement_iterations': 100, 'cpus': 2, 'memory': '2g',
                        'metric_version': manifest['metric_version'], 'metric_sha256': manifest['metric_sha256']},
        'dependencies': manifest['dependencies'], 'python': manifest['python'], 'baselines': baselines,
        'winner': {'candidate_id': winner['candidate_id'], 'candidate_digest': winner['digest'],
                   'score': winner['score'], **{key: winner['statistics'][key] for key in metric_fields}},
        'command': ['.venv/bin/python', '-m', 'case.deploy.baseline_private',
                    '--campaign', manifest['campaign']],
    }
    if 'boosting' in baselines:
        import joblib

        original_model = joblib.load(campaign / '.run/candidates/boosting/catboost-proba.joblib')
        trained_model = joblib.load(output / 'packages/boosting/catboost-proba.joblib')
        with TemporaryDirectory(prefix='ar12-catboost-check-') as name:
            directory = Path(name)
            original_model[1].save_model(str(directory / 'original.json'), format='json')
            trained_model[1].save_model(str(directory / 'trained.json'), format='json')
            original, trained = load(directory / 'original.json'), load(directory / 'trained.json')
        report['boosting_model_equivalence'] = {
            'vocabulary_equal': original_model[0].vocabulary_ == trained_model[0].vocabulary_,
            'idf_equal': bool((original_model[0].idf_ == trained_model[0].idf_).all()),
            'threshold_equal': original_model[2] == trained_model[2],
            'features_equal': original['features_info'] == trained['features_info'],
            'trees_equal': original['oblivious_trees'] == trained['oblivious_trees'],
            'scale_and_bias_equal': original['scale_and_bias'] == trained['scale_and_bias'],
            'different_metadata_fields': [key for key in original['model_info']
                                          if original['model_info'][key] != trained['model_info'].get(key)],
        }
    save(output / 'comparison.json', report)
    return output / 'comparison.json'


def run(campaign, names=NAMES):
    from case.deploy.arena import train_package
    from case.ways.baseline.retrain import prepare_inputs

    datasets, inputs = prepare_inputs(campaign)
    config = load(campaign / 'runtime.json')
    preparation = load(campaign / '.run/preparation.json')
    if preparation['state'] != 'ready':
        raise ValueError('A prepared campaign is required')
    # Resolve finalization read-only; never submit new candidates to the sealed private service.
    exports = [path for path in (campaign / 'exports').iterdir()
               if path.is_dir() and (path / 'manifest.json').is_file()
               and load(path / 'manifest.json').get('private_status') == 'complete']
    if len(exports) != 1:
        raise ValueError('Expected exactly one completed operator archive')
    output = Path(mkdtemp(prefix='baseline-private-', dir=campaign / '.run'))
    (output / 'packages').mkdir()
    manifest = {'state': 'training', 'kind': 'post_campaign_operator_comparison',
                'campaign': str(campaign.relative_to(ROOT)), 'seed': config['seed'],
                'original_batch_digest': load(exports[0] / 'manifest.json')['batch_digest'],
                'training_split': 'train', 'evaluation_split': 'private', 'inputs': inputs,
                'started_at': datetime.now(UTC).isoformat(), 'python': platform.python_version(),
                'dependencies': {name: importlib.metadata.version(name)
                                 for name in ('numpy', 'scipy', 'scikit-learn', 'torch', 'onnxruntime', 'catboost')},
                'candidates': {}}
    save(output / 'manifest.json', manifest)
    print(f'Results: {output}', flush=True)
    for name in names:
        manifest['candidates'][name] = {'state': 'training'}
        save(output / 'manifest.json', manifest)
        started = monotonic()
        with (output / f'{name}.train.log').open('w') as log:
            train_package(name, ROOT / 'case/ways/baseline' / name, datasets['train'],
                          output / 'packages' / name, log=log, seed=config['seed'])
        manifest['candidates'][name].update(
            state='trained', training_seconds=monotonic() - started,
            file_sha256={path.name: digest(path) for path in (output / 'packages' / name).iterdir()},
        )
        save(output / 'manifest.json', manifest)
        print(f'{name}: trained in {monotonic() - started:.1f}s', flush=True)
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'arena')}
    subprocess.run([ROOT / 'arena/.venv/bin/python', '-m', 'case.deploy.baseline_private',
                    '--campaign', str(campaign), '--evaluate-only', str(output),
                    '--candidate', *names], cwd=ROOT, env=env, check=True)
    completed = load(output / 'manifest.json')
    changed = [name for name in names if not completed['candidates'][name]['reproduces_original_snapshot']]
    if changed:
        reference_control(campaign, output, changed)
    print(f'Comparison: {comparison(campaign, output)}', flush=True)
    print(f'Completed: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=Path('case/campaign/ar12-new-metric-v5'))
    parser.add_argument('--evaluate-only', type=Path)
    parser.add_argument('--candidate', choices=NAMES, nargs='+', default=list(NAMES))
    args = parser.parse_args()
    campaign = args.campaign.resolve(strict=True)
    if args.evaluate_only:
        evaluate(campaign, args.evaluate_only.resolve(strict=True), args.candidate)
    else:
        run(campaign, args.candidate)


if __name__ == '__main__':
    main()
