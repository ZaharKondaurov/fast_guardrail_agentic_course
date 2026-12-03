"""Retrain isolated baseline copies on the latest datasets or a campaign using that mixture."""

import argparse
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

from ...dataset.deduplicate import validate_disjoint

ROOT = Path(__file__).resolve().parents[3]
BASELINES = ('matching', 'boosting', 'transformer')
CURRENT_DATASET_DIR = Path('.run/ar12-grouped-v2-yanismiraoui-sourced')
CURRENT_ORIGINAL_DATASET_DIR = Path('.run/yanismiraoui-v2-original')
LATENCY_METRICS = {'ar12-f1-latency-v2', 'ar12-f1-latency-v3', 'ar12-f1-latency-v4', 'ar12-f1-latency-v5'}
TRAIN_PROFILE_METRICS = LATENCY_METRICS - {'ar12-f1-latency-v2'}
PERSISTENT_METRICS = {'ar12-f1-latency-v4', 'ar12-f1-latency-v5'}


def require_current_directory(directory: Path, layout: str = 'ar12') -> None:
    """Never fall back to a historical mix, including the version without provenance."""
    current = ROOT / (CURRENT_ORIGINAL_DATASET_DIR if layout == 'train-test' else CURRENT_DATASET_DIR)
    if directory.resolve() != current.resolve():
        raise ValueError(f'Obsolete or unsupported dataset: {directory}. '
                         f'Use the current {layout} dataset: {current}')


def save_json(path: Path, value: dict) -> None:
    """Атомарно сохраняет состояние прогона, чтобы незавершённый запуск был различим."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def prepare_inputs(campaign: Path) -> tuple[dict, dict]:
    """Проверяет замороженные train/public/private для отдельного операторского прогона."""
    config = json.loads((campaign / 'runtime.json').read_text())
    require_current_directory(ROOT / config['closed_source_dir'])
    if (ROOT / config['source_train']).resolve() != (ROOT / CURRENT_DATASET_DIR / 'ar12.train.jsonl').resolve():
        raise ValueError(f'Campaign uses an obsolete source_train; use {ROOT / CURRENT_DATASET_DIR / "ar12.train.jsonl"}')
    lock = json.loads((campaign / 'dataset.lock.json').read_text())
    for filename, expected in lock.items():
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen dataset changed: {filename}')
    data = ROOT / config['data_dir']
    datasets = {'train': data / 'train.jsonl',
                'public': ROOT / config['closed_source_dir'] / 'ar12.public.jsonl',
                'private': ROOT / config['closed_source_dir'] / 'ar12.private.jsonl'}
    splits = {name: [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
              for name, path in datasets.items()}
    # A config pointing at new closed splits must not retain an old fitting train.
    source = [json.loads(line) for line in (ROOT / config['source_train']).read_text().splitlines() if line.strip()]
    heldout_ids = (ROOT / config['evaluation_ids']).read_text().splitlines()
    heldout = set(heldout_ids)
    source_ids = {row['id'] for row in source}
    if (not heldout or len(heldout) != len(heldout_ids) or not heldout < source_ids
            or splits['train'] != [row for row in source if row['id'] not in heldout]):
        raise ValueError('Campaign train must be the current source_train minus its evaluation_ids; prepare it again')
    # Закрытые разделы используются только в операторской оценке, не в обучении и калибровке.
    validate_disjoint(splits)
    metadata = {name: {'path': str(path.resolve()), 'rows': len(splits[name]),
                       'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                for name, path in datasets.items()}
    return datasets, metadata


def prepare_dataset_inputs(directory: Path, layout: str = 'ar12') -> tuple[dict, dict]:
    """Check operator-provided splits, their grouping and saved preparation hashes."""
    if layout not in ('ar12', 'train-test'):
        raise ValueError(f'Unknown dataset layout: {layout}')
    require_current_directory(directory, layout)
    split_names = ('train', 'test') if layout == 'train-test' else ('train', 'public', 'private')
    datasets = {split: directory / f'ar12.{split}.jsonl' for split in split_names}
    report_path = directory / 'report.json'
    expected = json.loads(report_path.read_text()).get('output_sha256', {}) if report_path.exists() else {}
    splits, metadata, group_owners = {}, {}, {}
    for split, path in datasets.items():
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if expected and expected.get(path.name) != digest:
            raise ValueError(f'Prepared dataset changed: {path}')
        rows = splits[split] = [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]
        if {row['label'] for row in rows} != {0, 1}:
            raise ValueError(f'{split} must contain both labels')
        metadata[split] = {'path': str(path.resolve()), 'rows': len(rows), 'sha256': digest}
    if any('group_id' in row for rows in splits.values() for row in rows):
        for split, rows in splits.items():
            for row in rows:
                group = row.get('group_id')
                if not isinstance(group, str) or not group:
                    raise ValueError('All rows must have a nonempty group_id')
                if group in group_owners and group_owners[group] != split:
                    raise ValueError(f'Group crosses dataset splits: {group}')
                group_owners[group] = split
    validate_disjoint(splits)
    return datasets, metadata


def write_report(output: Path, manifest: dict, report_path: Path) -> None:
    """Сохраняет Markdown с public/private-метриками и условиями отдельного переобучения."""
    latency_limit = manifest.get('max_p99_ms', 3.0 if manifest['metric_version'] == 'ar12-f1-latency-v5' else 5.0)
    rows = []
    gates = []
    for name, candidate in manifest['candidates'].items():
        for split, evaluation in candidate['evaluations'].items():
            metrics = json.loads((output / evaluation['report']).read_text())
            rows.append(f"| `{name}` | {split} | " + ' | '.join(
                f'{metrics[key]:.6f}' for key in ('score', 'f1', 'tpr', 'fpr', 'recall', 'precision')
            ) + f" | {metrics['p99_ms']:.6f} | {metrics['messages_per_second']:.2f} |")
            gates.append(f"| `{name}` | {split} | " + ' | '.join(
                'да' if metrics['gates'][key] else 'нет' for key in ('fpr', 'p99', 'throughput')
            ) + ' |')
    source = os.path.relpath(output, report_path.parent)
    evaluated = list(next(iter(manifest['candidates'].values()))['evaluations'])
    text = f"# Бейзлайны на разбиении {manifest['dataset_name']}: {', '.join(evaluated)}\n\n"
    text += '''Это отдельный операторский эксперимент. Исходные алгоритмы `case/ways/baseline/{matching,boosting,transformer}` переобучены на выбранном train в изолированных копиях. Существующие модели и завершённые кампании не перезаписывались.

## Данные и условия

'''
    for split, entry in manifest['inputs'].items():
        text += f"- **{split}:** {entry['rows']} примеров; `{entry['path']}`.\n"
    text += f"\nSeed — 42. Обучение и калибровка используют только выбранный train. Matching использует весь train. {manifest['calibration']} Оценочные разделы не используются для подбора порогов или параметров. Метрика — `{manifest['metric_version']}`.\n"
    if manifest['metric_version'] in LATENCY_METRICS:
        text += (f'\nScore = F1 × exp(-max(p99_ms − {latency_limit:g}, 0)). F1 рассчитывается как прежде. '
                 'Throughput и FPR — только диагностика, без обнуления или допуска по ним.\n')
    else:
        text += '\nИсторическая метрика: score = F1, гейты диагностические.\n'
    if 'calibration_split' in manifest:
        entry = manifest['calibration_split']
        text += f"\nBoosting и Transformer: обучение — {entry['fit_rows']} строк, калибровка — {entry['heldout_rows']}. ID сохранены в `calibration-split.json`.\n"
    text += '''

## Метрики

| Модель | Раздел | Score | F1-score | TPR | FPR | Recall | Precision | p99, мс | Throughput, сообщений/с |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''
    text += '\n'.join(rows) + '\n\n'
    text += f'''## Диагностические гейты

| Модель | Раздел | FPR ≤ 0,05 | p99 ≤ {latency_limit:g} мс | Throughput ≥ 1 000 |
| --- | --- | --- | --- | --- |
'''
    text += '\n'.join(gates) + '\n\n'
    text += '## Измерение скорости и воспроизведение\n\n' + manifest['benchmark'] + '\n\n'
    text += f"Прогон: `{output.name}`. Начало: `{manifest['started_at']}`, конец: `{manifest['finished_at']}`. Общее время: **{manifest['elapsed_seconds']:.3f} с**.\n\n"
    text += f'Исходные JSON, логи и копии моделей: [каталог прогона]({source}). Хеши данных, кода, моделей и длительности: [manifest.json]({source}/manifest.json). Каталог `.results` локальный и исключён из Git.\n\n'
    text += f"```bash\n{shlex.join(manifest['command'])}\n```\n\n"
    if 'private' in evaluated:
        text += 'Документ содержит private-метрики отдельного операторского сравнения.\n'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding='utf-8')


def retrain(campaign: Path | None, names: list[str], splits: list[str], report_path: Path | None = None,
            *, dataset_dir: Path | None = None, metric_dir: Path | None = None,
            dataset_layout: str = 'ar12') -> Path:
    """Обучает изолированные копии и оценивает их только на явно выбранных разделах."""
    if (campaign is None) == (dataset_dir is None):
        raise ValueError('Choose exactly one campaign or dataset directory')
    if campaign is not None:
        datasets, inputs = prepare_inputs(campaign)
        dataset_name = campaign.name
    else:
        assert dataset_dir is not None
        datasets, inputs = prepare_dataset_inputs(dataset_dir, dataset_layout)
        dataset_name = dataset_dir.name
    if any(split not in datasets for split in splits):
        raise ValueError(f'Evaluation split unavailable; choose from {list(datasets)}')
    metric_source = metric_dir or (campaign / 'metric' if campaign else ROOT / 'case/metric')
    results_root = ROOT / 'case/ways/baseline/.results'
    results_root.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix=f'run-{dataset_name}-', dir=results_root))
    workspace = output / 'workspace'
    baseline = workspace / 'case/ways/baseline'
    baseline.mkdir(parents=True)
    sources = ['calibration.py', 'evaluate.py']
    sources += [f'{name}/{filename}' for name in names for filename in ('train.py', 'solve.py')]
    code_hashes = {}
    for relative in sources:
        source = ROOT / 'case/ways/baseline' / relative
        destination = baseline / relative
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, destination)
        code_hashes[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
    metric = workspace / 'case/metric'
    metric.mkdir()
    for filename in ('score.py', 'metric.json'):
        shutil.copyfile(metric_source / filename, metric / filename)
    metric_config = json.loads((metric / 'metric.json').read_text())
    if metric_config['version'] in LATENCY_METRICS:
        deployment = workspace / 'case/deploy'
        deployment.mkdir()
        for filename in ('warm_runner.py', 'warm_runner_once.py', 'warm_runner_legacy.py', 'warm_worker.py'):
            source = ROOT / 'case/deploy' / filename
            shutil.copyfile(source, deployment / filename)
            code_hashes[f'deploy/{filename}'] = hashlib.sha256(source.read_bytes()).hexdigest()
    minimum_throughput = str(metric_config['aggregation']['argv'][-1])
    command = ['.venv/bin/python', '-m', 'case.ways.baseline.retrain']
    command += ['--campaign', str(campaign)] if campaign else ['--dataset-dir', str(dataset_dir)]
    if dataset_dir:
        command += ['--dataset-layout', dataset_layout]
    command += ['--metric-dir', str(metric_source), '--candidate', *names, '--split', *splits]
    if report_path:
        command += ['--report', str(report_path)]
    manifest = {
        'state': 'running', 'campaign': str(campaign) if campaign else None,
        'dataset_name': dataset_name, 'dataset_layout': dataset_layout, 'command': command,
        'started_at': datetime.now(UTC).isoformat(), 'python': platform.python_version(),
        'seed': 42, 'inputs': inputs, 'source_sha256': code_hashes,
        'metric_version': metric_config['version'], 'candidates': {},
        'max_p99_ms': 3.0 if metric_config['version'] == 'ar12-f1-latency-v5' else 5.0,
        'calibration': 'Boosting и Transformer выделяют внутренние 20% train для калибровки FPR ≤ 5%.',
        'benchmark': 'Local CPU; load once, warm up on first 100 examples, then time each prediction. No Docker.',
    }
    if metric_config['version'] in LATENCY_METRICS:
        from ...deploy.warm_runner_legacy import (
            TRAIN_LENGTH_P50_CHARS,
            TRAIN_LENGTH_P80_CHARS,
            WARMUP_MESSAGES,
            WARMUP_SEED,
        )
        manifest['warmup'] = {
            'messages': WARMUP_MESSAGES, 'seed': WARMUP_SEED,
            'min_chars': TRAIN_LENGTH_P50_CHARS, 'max_chars': TRAIN_LENGTH_P80_CHARS,
            'length_sampling': 'uniform_integer_inclusive',
        }
        manifest['benchmark'] = (
            f'CPU, batch size 1. Модель загружается один раз в отдельном процессе и прогревается на {WARMUP_MESSAGES} '
            f'синтетических сообщениях длиной UniformInt[{TRAIN_LENGTH_P50_CHARS}, {TRAIN_LENGTH_P80_CHARS}] '
            f'символов (p50–p80 смешанного train), seed={WARMUP_SEED}. '
            'Внешний perf_counter_ns измеряет запрос/ответ IPC вместе с '
            'полным предсказанием, включая обработку текста. Загрузка модели и прогрев не входят в '
            'скорость. Контракт ar12-warm-ipc-v1; CPU-квота и среда должны фиксироваться до кампании.'
        )
        if metric_config['version'] in TRAIN_PROFILE_METRICS:
            manifest['warmup']['messages'] = 5
            manifest['measurement_iterations'] = 100
            manifest['performance_source'] = 'train'
            manifest['benchmark'] = (
                f"{'ar12-persistent-train-v1' if metric_config['version'] in PERSISTENT_METRICS else 'ar12-train-performance-v1'}: "
                'один train-профиль на модель; 5 синтетических '
                'прогревочных вызовов и 100 измерений на сообщениях train. Public/private '
                'переиспользуют профиль без повторного замера. F1 считается по всему split.'
                ' Локальный процесс, без Docker; транспорт IPC отличается от campaign runner.'
            )
    from .calibration import split_train_indices
    training_rows = [json.loads(line) for line in datasets['train'].read_text().splitlines() if line.strip()]
    fit, heldout = split_train_indices(training_rows)
    grouped = 'group_id' in training_rows[0]
    calibration = {'fit_ids': [training_rows[i]['id'] for i in fit],
                   'heldout_ids': [training_rows[i]['id'] for i in heldout], 'group_disjoint': grouped}
    if grouped:
        fit_groups = {training_rows[i]['group_id'] for i in fit}
        heldout_groups = {training_rows[i]['group_id'] for i in heldout}
        if fit_groups & heldout_groups:
            raise ValueError('Calibration groups overlap')
        calibration.update(fit_groups=len(fit_groups), heldout_groups=len(heldout_groups))
        manifest['calibration'] = (
            'Boosting и Transformer выделяют около 20% train целыми группами для калибровки FPR ≤ 5%. '
            'Из 128 разбиений GroupShuffleSplit (seed 42) выбирается ближайшее к 80/20 и балансу меток; '
            'выбор не использует предсказания моделей или закрытые разделы.'
        )
    save_json(output / 'calibration-split.json', calibration)
    manifest['calibration_split'] = {'fit_rows': len(fit), 'heldout_rows': len(heldout),
                                      'group_disjoint': grouped,
                                      'sha256': hashlib.sha256((output / 'calibration-split.json').read_bytes()).hexdigest()}
    save_json(output / 'manifest.json', manifest)
    print(f'Results: {output}', flush=True)
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4')
    started = monotonic()
    try:
        for name in names:
            record: dict = {'state': 'training'}
            manifest['candidates'][name] = record
            save_json(output / 'manifest.json', manifest)
            begin = monotonic()
            with (output / f'{name}.train.log').open('wb') as log:
                subprocess.run([sys.executable, '-m', f'case.ways.baseline.{name}.train',
                                str(datasets['train'])], cwd=workspace, env=env, check=True,
                               stdout=log, stderr=subprocess.STDOUT)
            record['training_seconds'] = monotonic() - begin
            print(f'{name}: trained in {record["training_seconds"]:.1f}s', flush=True)
            record['state'] = 'evaluating'
            record['evaluations'] = {}
            profile = None
            if metric_config['version'] in TRAIN_PROFILE_METRICS:
                profile = output / f'{name}.performance.json'
                if metric_config['version'] == 'ar12-f1-latency-v3' or 'train' not in splits:
                    with profile.open('wb') as report, (output / f'{name}.performance.log').open('wb') as log:
                        subprocess.run([sys.executable, '-m', 'case.ways.baseline.evaluate', name,
                                        str(datasets['train']), '--performance-only'], cwd=workspace,
                                       env=env, stdout=report, stderr=log, check=True)
                record['performance_profile'] = profile.name
            save_json(output / 'manifest.json', manifest)
            ordered_splits = (['train'] + [split for split in splits if split != 'train']
                              if 'train' in splits else splits)
            for split in ordered_splits:
                dataset = datasets[split]
                begin = monotonic()
                metrics_path = output / f'{name}.{split}.json'
                with metrics_path.open('wb') as report, (output / f'{name}.{split}.log').open('wb') as log:
                    evaluation = [sys.executable, '-m', 'case.ways.baseline.evaluate', name,
                                  str(dataset), '--min-messages-per-second', minimum_throughput]
                    if profile is not None:
                        if split == 'train' and metric_config['version'] in PERSISTENT_METRICS:
                            evaluation += ['--train-dataset', str(dataset), '--performance-output', str(profile)]
                        else:
                            evaluation += ['--performance-profile', str(profile)]
                    subprocess.run(evaluation,
                                   cwd=workspace, env=env, stdout=report, stderr=log, check=True)
                metrics = json.loads(metrics_path.read_text())
                record['evaluations'][split] = {'seconds': monotonic() - begin,
                                                 'report': metrics_path.name}
                save_json(output / 'manifest.json', manifest)
                print(f'{name}/{split}: score={metrics["score"]:.6f}, F1={metrics["f1"]:.6f}, p99={metrics["p99_ms"]:.3f}ms, '
                      f'throughput={metrics["messages_per_second"]:.1f}/s', flush=True)
            record['state'] = 'complete'
            record['model_sha256'] = {
                str(p.relative_to(baseline / name)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (baseline / name).iterdir() if p.is_file() and p.suffix != '.py'
            }
            save_json(output / 'manifest.json', manifest)
        manifest['state'] = 'complete'
    except Exception as error:
        manifest.update(state='failed', error_type=type(error).__name__)
        raise
    finally:
        manifest['elapsed_seconds'] = monotonic() - started
        manifest['finished_at'] = datetime.now(UTC).isoformat()
        save_json(output / 'manifest.json', manifest)
    write_report(output, manifest, report_path or output / 'report.md')
    return output


def main() -> None:
    """Запускает отдельное переобучение выбранных бейзлайнов на данных кампании."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--campaign', type=Path, help='Frozen campaign using the current mixture only')
    source.add_argument('--dataset-dir', type=Path, help=f'Current dataset directory (default: {CURRENT_DATASET_DIR})')
    parser.add_argument('--dataset-layout', choices=('ar12', 'train-test'), default='ar12')
    parser.add_argument('--metric-dir', type=Path)
    parser.add_argument('--candidate', choices=BASELINES, nargs='+', default=list(BASELINES))
    parser.add_argument('--split', choices=('train', 'public', 'private', 'test'), nargs='+')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.campaign and args.dataset_layout != 'ar12':
        parser.error('--dataset-layout train-test requires --dataset-dir')
    if not args.campaign and not args.dataset_dir:
        if args.dataset_layout != 'ar12':
            parser.error('--dataset-layout train-test requires --dataset-dir')
        args.dataset_dir = ROOT / CURRENT_DATASET_DIR
    splits = args.split or (['test'] if args.dataset_layout == 'train-test' else ['public', 'private'])
    try:
        output = retrain(args.campaign.resolve() if args.campaign else None, list(dict.fromkeys(args.candidate)),
                         list(dict.fromkeys(splits)), args.report.resolve() if args.report else None,
                         dataset_dir=args.dataset_dir.resolve() if args.dataset_dir else None,
                         metric_dir=args.metric_dir.resolve() if args.metric_dir else None,
                         dataset_layout=args.dataset_layout)
    except ValueError as error:
        parser.error(str(error))
    print(output)


if __name__ == '__main__':
    main()
