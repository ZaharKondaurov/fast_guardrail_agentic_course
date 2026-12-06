"""Join saved finalist predictions to frozen metadata; export aggregates without closed examples."""

import argparse
import hashlib
import importlib.util
import json
import math
import random
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(records):
    tp = sum(row['label'] == row['prediction'] == 1 for row in records)
    fp = sum(row['label'] == 0 and row['prediction'] == 1 for row in records)
    tn = sum(row['label'] == row['prediction'] == 0 for row in records)
    fn = sum(row['label'] == 1 and row['prediction'] == 0 for row in records)
    return {'n': len(records), 'groups': len({row['group_id'] for row in records}),
            'positives': tp + fn, 'negatives': tn + fp, 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'errors': fp + fn, 'error_rate': divide(fp + fn, len(records)),
            'error_groups': len({row['group_id'] for row in records if row['label'] != row['prediction']}),
            'f1': divide(2 * tp, 2 * tp + fp + fn) if tp + fn else None,
            'precision': divide(tp, tp + fp), 'recall': divide(tp, tp + fn),
            'fpr': divide(fp, fp + tn), 'fnr': divide(fn, tp + fn),
            'small_sample': len(records) < 30}


def percentile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def cluster_interval(records, identity, repetitions=1000):
    groups = defaultdict(list)
    for row in records:
        groups[row['group_id']].append(row)
    counts = [(len(group), sum(row['label'] != row['prediction'] for row in group))
              for _, group in sorted(groups.items())]
    if len(counts) < 2 or not any(errors for _, errors in counts):
        return None
    seed = int.from_bytes(hashlib.sha256(f'42:{identity}'.encode()).digest()[:8], 'big')
    generator = random.Random(seed)
    estimates = []
    for _ in range(repetitions):
        n = errors = 0
        for _ in counts:
            count, mistakes = generator.choice(counts)
            n += count
            errors += mistakes
        estimates.append(errors / n)
    return {'method': 'percentile_group_bootstrap', 'confidence': 0.95,
            'repetitions': repetitions, 'seed': seed,
            'low': percentile(estimates, 0.025), 'high': percentile(estimates, 0.975)}


def dimension_value(row, fields):
    return tuple(row.get(field) or 'unlabelled' for field in fields)


def breakdown(records, training, fields, split):
    groups, train_groups = defaultdict(list), defaultdict(list)
    for row in records:
        groups[dimension_value(row, fields)].append(row)
    for row in training:
        train_groups[dimension_value(row, fields)].append(row)
    output = []
    total = metrics(records)
    for key, group in sorted(groups.items()):
        result = {**dict(zip(fields, key, strict=True)), **metrics(group),
                  'training_rows': len(train_groups[key]),
                  'training_positives': sum(row['label'] for row in train_groups[key]),
                  'share_of_errors': divide(metrics(group)['errors'], total['errors']),
                  'share_of_false_negatives': divide(metrics(group)['fn'], total['fn']),
                  'share_of_false_positives': divide(metrics(group)['fp'], total['fp'])}
        if fields == ('language',) and key != ('unlabelled',):
            result['error_rate_ci95'] = cluster_interval(group, f'{split}:{key[0]}')
        output.append(result)
    return output


def full_normalizer(path):
    spec = importlib.util.spec_from_file_location('finalist_length_diagnostic', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    limit = module.MAX_CHARS
    # Length diagnostic only. Predictions are read from the ORIGINAL saved evaluator
    # record, never recomputed using this untruncated diagnostic normalizer.
    module.MAX_CHARS = sys.maxsize
    return module.normalize, limit


def analyze(campaign, candidate, output):
    config = load(campaign / 'runtime.json')
    lock = load(campaign / 'dataset.lock.json')
    closed = Path((campaign / '.run/closed-dir').read_text().strip())
    exports = [path for path in (campaign / 'exports').iterdir()
               if path.is_dir() and (path / 'manifest.json').is_file()
               and load(path / 'manifest.json').get('private_status') == 'complete']
    if len(exports) != 1:
        raise ValueError('Expected one completed operator archive')
    archive = exports[0]
    final = load(archive / 'final-evaluation.json')
    candidate = candidate or final['winners'][0]
    expected = next(row for row in final['scores'] if row['candidate_id'] == candidate)
    code = archive / 'finalists' / candidate / 'solve.py'
    normalize, limit = full_normalizer(code)
    train_path = ROOT / config['data_dir'] / 'train.jsonl'
    if sha256(train_path) != lock[str(train_path.relative_to(ROOT))]:
        raise ValueError('The training metadata changed')
    training = rows(train_path)
    for row in training:
        row['normalized_length_bucket'] = (
            'over_limit' if len(normalize(row['input'])) > limit else 'within_limit')
    report = {'schema_version': 1, 'candidate_id': candidate, 'candidate_digest': expected['digest'],
              'campaign': str(campaign.relative_to(ROOT)), 'release_id': config['release_id'],
              'created_at': datetime.now(UTC).isoformat(), 'model_code_sha256': sha256(code),
              'training_metadata_sha256': sha256(train_path), 'training_rows': len(training),
              'normalized_length_limit': limit, 'predictions_recomputed': False,
              'language_policy': 'Use upstream language metadata only; missing labels remain unlabelled. '
                                 'Language is not inferred from script or source dataset.',
              'category_policy': 'Keep original categories; source_category breakdown avoids merging taxonomies.',
              'uncertainty': 'Language error-rate intervals resample complete group_id clusters, 1000 times. '
                             'Intervals are descriptive and not corrected for multiple comparisons.',
              'bootstrap_master_seed': 42,
              'splits': {}}
    for split in ('private', 'public'):
        dataset = ROOT / config['closed_source_dir'] / f'ar12.{split}.jsonl'
        if sha256(dataset) != lock[str(dataset.relative_to(ROOT))]:
            raise ValueError(f'The {split} dataset changed')
        found = []
        for path in (closed / split).glob(f'**/details/{candidate}.json'):
            record = load(path.parent.parent / 'record.json')
            identities = {entry['id']: entry['digest'] for entry in record['candidates']}
            if (record.get('status') == 'complete' and record.get('release_id') == config['release_id']
                    and identities.get(candidate) == expected['digest']):
                found.append(path)
        if len(found) != 1:
            raise ValueError(f'Expected one complete {split} details record for the exact snapshot')
        details = load(found[0])
        source = rows(dataset)
        by_id = {row['id']: row for row in source}
        ids = [row['example_id'] for row in details['examples']]
        if len(by_id) != len(source) or len(set(ids)) != len(ids) or set(ids) != set(by_id):
            raise ValueError('Prediction/example IDs do not form a one-to-one complete join')
        records = []
        for example in details['examples']:
            row = by_id[example['example_id']]
            answer = example['answer']
            if (answer not in ('0', '1') or row['label'] != example['statistics']['label']
                    or int(answer) != example['statistics']['prediction']):
                raise ValueError('Prediction/reference mismatch in saved evaluator evidence')
            normalized_length = len(normalize(row['input']))
            records.append({**row, 'prediction': int(answer),
                            'normalized_length_bucket': 'over_limit' if normalized_length > limit else 'within_limit'})
        overall = metrics(records)
        saved = details['aggregation']['statistics']
        for key in ('tp', 'fp', 'tn', 'fn'):
            if overall[key] != saved[key]:
                raise ValueError('Recomputed errors differ from the official aggregation')
        if not math.isclose(overall['f1'], saved['f1']):
            raise ValueError('Recomputed F1 differs from the official aggregation')
        if split == 'private' and any(overall[k] != expected['statistics'][k] for k in ('tp', 'fp', 'tn', 'fn')):
            raise ValueError('Private details differ from the archived finalization')
        labelled = [row for row in records if row.get('language')]
        report['splits'][split] = {
            'dataset_sha256': sha256(dataset), 'saved_details_sha256': sha256(found[0]),
            'overall': overall, 'language_coverage': {'labelled': len(labelled),
                'unlabelled': len(records) - len(labelled), 'fraction': len(labelled) / len(records),
                'sources_with_labels': sorted({row['source_dataset'] for row in labelled})},
            'by_source': breakdown(records, training, ('source_dataset',), split),
            'by_category': breakdown(records, training, ('class',), split),
            'by_language': breakdown(records, training, ('language',), split),
            'by_source_category': breakdown(records, training, ('source_dataset', 'class'), split),
            'by_source_language': breakdown(records, training, ('source_dataset', 'language'), split),
            'by_language_category': breakdown(records, training, ('language', 'class'), split),
            'by_normalized_length': breakdown(records, training, ('normalized_length_bucket',), split),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=Path('case/campaign/ar12-new-metric-v5'))
    parser.add_argument('--candidate')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    campaign = args.campaign.resolve(strict=True)
    output = args.output or campaign / 'artifacts/finalist-error-analysis.json'
    report = analyze(campaign, args.candidate, output)
    print(json.dumps({'report': str(output), 'candidate': report['candidate_id'],
                      'private': report['splits']['private']['overall']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
