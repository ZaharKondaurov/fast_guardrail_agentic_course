"""Freeze or verify AR-12 grouped latency campaign inputs before preparation."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluator.metric_package import (
    freeze_metric,
    load_metric,
    metric_package_provenance,
)

from case.dataset.deduplicate import validate_disjoint
from case.dataset.export_arena import export_arena
from case.dataset.prepare_split import prepare_split


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_or_verify(path, values):
    if path.exists():
        if json.loads(path.read_text()) != values:
            raise SystemExit(f'Frozen data mismatch: {path}; restore the original inputs')
    else:
        with path.open('x') as stream:
            stream.write(json.dumps(values, indent=2) + '\n')


def freeze_campaign(campaign: Path) -> None:
    config = json.loads((campaign / 'runtime.json').read_text())
    source = Path(config['closed_source_dir'])
    data = Path(config['data_dir'])
    metric = campaign / 'metric'
    started = any((campaign / name).exists() for name in (
        '.run/preparation.json', '.run/search.sqlite3',
        '.run/agent-journal/search.sqlite3', '.run/agent-workspace',
    ))
    required = [metric, data, campaign / 'dataset.lock.json', campaign / 'closed-arena.lock.json']
    if started and any(not path.exists() for path in required):
        raise SystemExit('Preparation has started: restore missing frozen files; do not freeze new inputs')

    if not metric.exists():
        with TemporaryDirectory() as directory:
            staged = Path(directory)
            for name in ('metric.json', 'score.py'):
                shutil.copyfile(Path('case/metric') / name, staged / name)
            freeze_metric(staged, metric)
    if load_metric(metric).version not in {'ar12-f1-latency-v2', 'ar12-f1-latency-v3',
                                         'ar12-f1-latency-v4', 'ar12-f1-latency-v5'}:
        raise SystemExit('Unexpected metric version')
    metric_package_provenance(metric)

    if not data.exists():
        data.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        prepare_split(Path(config['source_train']), Path(config['evaluation_ids']), data)
    paths = {
        'train': data / 'train.jsonl', 'evaluation': data / 'evaluation.jsonl',
        'public': source / 'ar12.public.jsonl', 'private': source / 'ar12.private.jsonl',
    }
    rows = {split: [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
                    if line.strip()] for split, path in paths.items()}
    validate_disjoint(rows)
    owners = {}
    for split, records in rows.items():
        for row in records:
            if owners.setdefault(row['group_id'], split) != split:
                raise SystemExit('A group crosses dataset splits')

    files = [source / f'ar12.{split}.jsonl' for split in ('train', 'public', 'private')]
    files += [source / 'report.json', Path(config['evaluation_ids'])]
    files += [data / name for name in ('train.jsonl', 'evaluation.jsonl', 'evaluation.arena.jsonl')]
    freeze_or_verify(campaign / 'dataset.lock.json', {str(path): digest(path) for path in files})

    with TemporaryDirectory() as directory:
        closed = {}
        for split in ('public', 'private'):
            exported = Path(directory) / f'{split}.jsonl'
            export_arena(source / f'ar12.{split}.jsonl', exported)
            closed[exported.name] = digest(exported)
        freeze_or_verify(campaign / 'closed-arena.lock.json', closed)
    print('Frozen metric, dataset boundaries and data locks: verified')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args()
    freeze_campaign(args.campaign)


if __name__ == '__main__':
    main()
