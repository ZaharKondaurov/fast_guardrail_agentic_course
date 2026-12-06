"""Archive an operator-stopped campaign without pretending it completed private evaluation."""

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluator.search import Journal

from case.deploy.export_campaign import (
    ROUND_COPIES,
    copy_artifact,
    copy_directory,
    evaluation_records,
    evaluation_summary,
    matches_release,
    write_hypotheses,
    write_json,
    write_snapshots,
)
from case.deploy.lineage import write_lineage
from case.deploy.score_curves import write_score_curves


def export_stopped(campaign: Path, output: Path | None = None) -> Path:
    campaign = campaign.resolve(strict=True)
    run = campaign / '.run'
    workspace = run / 'agent-workspace'
    agent = workspace / 'campaign'
    journal_path = (run / 'search.sqlite3').resolve(strict=True)
    journal = Journal(journal_path)
    exported = journal.export()
    status = exported['campaign']
    if not status['stopped'] or status['running']:
        raise ValueError('Stop the campaign and settle cancelled measurements before archiving')
    receipt = json.loads((run / 'operator-stop.json').read_text())
    if (receipt['stopped_at'] != status['stopped_at'] or not receipt.get('agents_stopped')
            or not receipt.get('public_service_stopped')
            or receipt.get('private_status') != 'not_run_by_operator_request'):
        raise ValueError('Expected matching operator termination evidence without private')
    closed = Path((run / 'closed-dir').read_text().strip()).resolve(strict=True)
    if next(evaluation_records(closed / 'private'), None) is not None:
        raise ValueError('Private has a saved evaluation; do not label it as not run')
    if status['finalization'] is not None:
        raise ValueError('Use the finalized campaign exporter for a frozen finalist batch')
    runtime = json.loads((campaign / 'runtime.json').read_text())
    metric = json.loads((campaign / 'metric/metric.json').read_text())
    stamp = datetime.fromisoformat(status['stopped_at']).strftime('%Y%m%dT%H%M%SZ')
    output = (output or campaign / 'exports' / f'stopped-{stamp}').absolute()
    if output.is_relative_to(run):
        raise ValueError('Stopped archive must be outside the campaign .run directory; use campaign/exports')
    if (output.resolve() != output or output.is_relative_to(workspace)
            or output.is_relative_to(run / 'agent-journal') or output.is_relative_to(run / 'model-traces')):
        raise ValueError('Stopped archive must stay outside agent mounts and symlinks')
    identity = {'schema_version': 1, 'campaign': str(campaign), 'stopped_at': status['stopped_at'],
                'campaign_state': 'stopped_early', 'visibility': 'operator_only',
                'private_status': 'not_run_by_operator_request'}
    if output.exists():
        previous = json.loads((output / 'manifest.json').read_text())
        if (all(previous.get(key) == value for key, value in identity.items())
                and previous.get('archive_complete') and previous.get('files')
                and all((output / name).is_file() for name in previous['files'])):
            return output
        raise FileExistsError(output)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        scratch = Path(temporary)
        staged = scratch / 'artifacts'
        staged.mkdir(mode=0o700)
        for root in (campaign, agent):
            for path in root.glob('*.md'):
                copy_artifact(path, staged / path.name)
        for name in ('runtime.json', 'dataset.lock.json', 'closed-arena.lock.json',
                     'evaluation-ids.txt', 'evaluation-selection.json'):
            if (campaign / name).is_file():
                copy_artifact(campaign / name, staged / name)
        for name in ('operator-stop.json', 'preparation.json', 'runner-image.txt'):
            if (run / name).is_file():
                copy_artifact(run / name, staged / name)
        copy_directory(campaign / 'metric', staged / 'metric')
        if (run / 'performance').is_dir():
            copy_directory(run / 'performance', staged / 'operator/performance')
        if (run / 'model-traces').is_dir():
            copy_directory(run / 'model-traces', staged / 'operator/model-traces')
        for name in ('board', 'work', 'results'):
            if (agent / name).is_dir():
                copy_directory(agent / name, staged / name,
                               skip=ROUND_COPIES if name == 'board' else frozenset())
        write_json(staged / 'results/journal-export.json', exported)
        with (sqlite3.connect(f'{journal_path.as_uri()}?mode=ro', uri=True) as source,
              sqlite3.connect(staged / 'results/search.sqlite3') as destination):
            source.backup(destination)
        write_hypotheses(agent, exported, staged)
        snapshots = write_snapshots(journal, staged / 'snapshots.zip', scratch)
        write_json(staged / 'snapshot-index.json', snapshots)
        write_json(staged / 'finalists.json', {'status': 'not_selected', 'candidates': []})
        write_json(staged / 'final-evaluation.json', {
            'status': 'not_run_by_operator_request', 'split': 'private', 'winner': None,
            'campaign_complete': False, 'reason': receipt['source'],
        })
        registered = {row['candidate_id']: row['digest'] for row in exported['candidates']}
        for record in evaluation_records(closed / 'public'):
            if not matches_release(record, runtime, metric, 'public'):
                continue
            if any(registered.get(row['id']) != row['digest'] for row in record['candidates']):
                continue
            summary = evaluation_summary(record)
            if record.get('failure'):
                summary['failure'] = record['failure']
            write_json(staged / 'operator/public' / f'{record["batch_digest"]}.json', summary)
        write_lineage(exported, {'candidates': []}, staged)
        write_score_curves(journal, metric, staged)
        completed = [row for row in exported['measurements'] if row['state'] == 'succeeded']
        cancelled = receipt.get('cancelled_measurements', [])
        lines = [
            '# Частичные результаты остановленной кампании', '',
            f'Кампания: {campaign.name}. Остановлена оператором: {status["stopped_at"]}.', '',
            ('Поиск прекращён до исчерпания бюджета. Private не проводился по явной команде '
            'оператора; финалисты и победитель не выбраны. Архив не означает полного '
            'выполнения исходных условий кампании.'), '',
            (f'Сохранено предложений: {len(exported["candidates"])} из {status["max_solutions"]}. '
            f'Успешных измерений: {len(completed)}.'), '',
            *[f'- {row["candidate_id"]}, {row["comparison"]["split"]}: score={row["score"]:.8f}.'
              for row in completed], '',
            (f'Отменённые измерения: {", ".join(cancelled) or "нет"}. '
            'Им не присваивается численный score.'), '',
            ('В архиве: документы, гипотезы, ревью, диалоги и логи, снимки всех предложений, '
            'исходные модельные трейсы (если записаны), '
            'резервная копия SQLite, экспорт журнала, родословная, кривые и сохранённая '
            'агрегатная public-диагностика. Сырые закрытые сообщения, ключи и токены не копируются. '
            'Незавершённые подробности public остаются в операторском состоянии оценщика.'), '',
        ]
        (staged / 'stopped-report.md').write_text('\n'.join(lines), encoding='utf-8')
        files = [str(path.relative_to(staged)) for path in sorted(staged.rglob('*')) if path.is_file()]
        write_json(staged / 'manifest.json', {
            **identity, 'archive_complete': True, 'campaign_complete': False, 'files': files,
            'proposals': len(exported['candidates']), 'successful_measurements': len(completed),
            'cancelled_measurements': cancelled,
        })
        staged.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(export_stopped(args.campaign, args.output))


if __name__ == '__main__':
    main()
