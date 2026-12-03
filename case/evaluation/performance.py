"""Trusted, campaign-scoped performance profiles: measured on train, read-only on closed splits."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from evaluator.runner import HarnessRunner

from case.deploy.warm_runner import BENCHMARK_CONTRACT, sample_train_messages

METRIC_VERSION = 'ar12-f1-latency-v5'
CONTRACTS = {'ar12-f1-latency-v3': 'ar12-train-performance-v1',
             'ar12-f1-latency-v4': BENCHMARK_CONTRACT, METRIC_VERSION: BENCHMARK_CONTRACT}


def save(path, value):
    with NamedTemporaryFile(mode='w', dir=path.parent, prefix='.profile-', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def profile_path(settings, digest, contract=BENCHMARK_CONTRACT):
    directory = os.environ.get('AR12_PERFORMANCE_DIR')
    if not directory:
        raise ValueError('Train performance storage is required for this metric')
    identity = {'candidate_digest': digest, 'runner_image': settings.runner_image,
                'release_id': settings.release_id, 'benchmark': contract}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return Path(directory) / f'{key}.json', identity


def validate(profile, identity):
    if (not isinstance(profile, dict) or any(profile.get(k) != v for k, v in identity.items())
            or profile.get('source_split') != 'train' or profile.get('warmup_iterations') != 5
            or profile.get('measurement_iterations') != 100
            or type(profile.get('seed')) is not int or profile['seed'] != 42
            or not isinstance(profile.get('durations_ns'), list) or len(profile['durations_ns']) != 100
            or any(type(v) is not int or v <= 0 for v in profile['durations_ns'])):
        raise ValueError('Invalid trusted train performance profile')
    return profile


def read_profile(metric, settings, digest):
    if metric.version not in CONTRACTS:
        return None
    path, identity = profile_path(settings, digest, CONTRACTS[metric.version])
    if path.is_symlink():
        raise ValueError('Performance profiles cannot be symlinks')
    return validate(json.loads(path.read_text()), identity)


def ensure_profile(metric, settings, candidate_dir, digest, examples, runner):
    if metric.version not in CONTRACTS:
        return None
    path, identity = profile_path(settings, digest, CONTRACTS[metric.version])
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            previous = read_profile(metric, settings, digest)
            assert previous is not None
            return {**previous, 'cache_hit': True}
        rows = [example.model_dump() for example in examples]
        messages = sample_train_messages(rows)
        arguments = {'ar12_performance': CONTRACTS[metric.version]}
        if isinstance(runner, HarnessRunner):
            selected, parameters = runner.selection(candidate_dir)
            if parameters:
                raise ValueError('This benchmark requires a standalone classifier without harness parameters')
        else:
            selected = runner
        from case.evaluation.sessions import CURRENT
        session = CURRENT.get()
        result = (session.measure(messages) if session is not None
                  else selected(candidate_dir, json.dumps(messages), parameters=arguments))
        measured = json.loads(result.answer)
        if not isinstance(measured, dict) or measured.get('benchmark') != identity['benchmark']:
            raise ValueError('Unexpected train performance contract')
        profile = validate({**measured, **identity}, identity)
        profile['wall_seconds'] = result.wall_seconds
        profile['usage'] = result.usage
        profile['train_workload_digest'] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        save(path, profile)
        return {**profile, 'cache_hit': False}
