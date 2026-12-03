"""Atomically collect completed campaigns; closed evaluation summaries stay operator-only."""

import argparse
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from evaluator.candidates import materialize_candidate
from evaluator.client import pack_candidate
from evaluator.contracts import Submission
from evaluator.search import Journal
from pydantic import ValidationError

from case.deploy.lineage import write_lineage
from case.deploy.score_curves import write_score_curves
from case.deploy.upload_limits import MAX_BODY_BYTES as MAX_BUNDLE_BYTES

# Round implementations are already preserved in the immutable journal snapshots.
SKIP = {'arena', '.venv', '.git', '__pycache__', 'controller.lock'}
ROUND_COPIES = {'candidate', 'parents', 'review-snapshot', 'public-snapshot'}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def copy_artifact(source: Path, destination: Path) -> None:
    """Copy regular files, preserving executable bits and rejecting host links."""
    if source.resolve() != source.absolute() or not source.is_file():
        raise ValueError(f'Expected a regular artifact: {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_directory(source: Path, destination: Path, *, skip: set[str] | frozenset[str] = frozenset()) -> None:
    """Walk explicit artifact roots only; do not follow symlinks or copy credentials."""
    if source.is_symlink():
        raise ValueError(f'Unexpected symlink: {source}')
    for path in sorted(source.iterdir()):
        if path.name in SKIP | set(skip) or path.name.startswith('.env'):
            continue
        if path.is_symlink():
            raise ValueError(f'Unexpected symlink in artifacts: {path}')
        if path.is_dir():
            copy_directory(path, destination / path.name, skip=skip)
        elif path.is_file():
            copy_artifact(path, destination / path.name)


def write_snapshots(journal: Journal, archive_path: Path, scratch: Path) -> list[dict]:
    """Archive immutable proposals once, including metadata for unavailable packages."""
    index = []
    with ZipFile(archive_path, 'x', compression=ZIP_DEFLATED) as archive:
        for candidate in journal.export()['candidates']:
            identifier = candidate['candidate_id']
            safe = identifier if re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', identifier) else 'invalid-id'
            prefix = f'{candidate["proposal"]:06d}-{safe}'
            row = {'candidate_id': identifier, 'proposal': candidate['proposal'], 'digest': candidate['digest']}
            if candidate.get('snapshot_error'):
                row.update(status='unavailable', error=candidate['snapshot_error'])
            else:
                snapshot = scratch / prefix
                journal.restore(identifier, snapshot)
                for file in sorted(snapshot.rglob('*')):
                    if file.is_file():
                        archive.write(file, Path(prefix) / file.relative_to(snapshot))
                row.update(status='saved', prefix=prefix, bundle_error=candidate.get('bundle_error'))
            index.append(row)
    return index


def evaluation_records(state: Path | None):
    """Read evaluator record locations without descending into submitted candidate code."""
    if state is None:
        return
    for dataset in sorted(state.iterdir()):
        if not re.fullmatch(r'[0-9a-f]{64}', dataset.name) or not dataset.is_dir():
            continue
        paths = [dataset / 'record.json']
        # Arena public runs live at <dataset>/public/<batch>/, unlike private's dataset record.
        roots = [dataset]
        public = dataset / 'public'
        if public.is_symlink():
            raise ValueError('Linked evaluator records are forbidden')
        if public.is_dir():
            roots.append(public)
        paths.extend(child / 'record.json' for root in roots for child in sorted(root.iterdir())
                     if re.fullmatch(r'[0-9a-f]{64}', child.name) and child.is_dir())
        for path in paths:
            if path.is_file():
                if path.resolve() != path.absolute():
                    raise ValueError('Linked evaluator records are forbidden')
                yield json.loads(path.read_text())


def matches_release(record: dict, runtime: dict, metric: dict, split: str) -> bool:
    provenance = record.get('provenance', {})
    return (record.get('release_id') == runtime['release_id']
            and provenance.get('split') == split
            and provenance.get('metric', {}).get('version') == metric['version'])


def evaluation_summary(record: dict) -> dict:
    """Retain aggregate metrics and resources without raw examples or service paths."""
    provenance = record['provenance']
    return {
        **{key: record[key] for key in ('status', 'batch_digest', 'release_id', 'scores', 'winners')
           if key in record},
        'provenance': {key: provenance[key] for key in
                       ('split', 'dataset_digest', 'metric', 'runner_image', 'finalists', 'output_count')
                       if key in provenance},
        'candidates': [{key: item[key] for key in ('id', 'digest')} for item in record['candidates']],
    }


def finalist_bundle(agent: Path, journal: Journal, batch: str, private: dict | None,
                    scratch: Path) -> Submission:
    """Recover the exact frozen submission, even if the finalizer used another filename."""
    if private is not None:
        packed = []
        for index, candidate in enumerate(private['candidates']):
            directory = scratch / f'finalist-{index}'
            journal.restore(candidate['id'], directory)
            frozen = pack_candidate(candidate['id'], directory)
            if frozen.digest() != candidate['digest']:
                raise ValueError('Private finalist digest differs from registered snapshot')
            packed.append(frozen)
        bundle = Submission(candidates=packed)
        if bundle.digest() != batch:
            raise ValueError('Private finalists differ from frozen submission')
        return bundle
    paths = [agent / 'finalists.json']
    # Legacy finalizers could put the submission under work/ instead of campaign/.
    paths.extend(path for path in agent.rglob('*.json')
                 if not (SKIP | ROUND_COPIES).intersection(path.relative_to(agent).parts))
    for path in paths:
        if not path.is_file() or path.stat().st_size > MAX_BUNDLE_BYTES:
            continue
        if path.resolve() != path.absolute():
            raise ValueError('Linked finalist bundles are forbidden')
        try:
            bundle = Submission.model_validate_json(path.read_bytes())
        except ValidationError:
            continue
        if bundle.digest() == batch:
            registered = {row['candidate_id']: row['digest'] for row in journal.export()['candidates']}
            if any(registered.get(item.id) != item.digest() for item in bundle.candidates):
                raise ValueError('Finalist differs from registered snapshot')
            return bundle
    raise ValueError('Cannot locate the frozen finalist submission')


def write_hypotheses(agent: Path, exported: dict, output: Path) -> None:
    """Keep every planned task, including rejected and unregistered attempts."""
    hypotheses = []
    planned = set()
    for path in sorted((agent / 'board/rounds').glob('round-*.json')):
        state = json.loads(path.read_text())
        for task in state['tasks']:
            hypotheses.append({'round': state['number'], **task})
            planned.add(task['candidate_id'])
    hypotheses.extend(row for row in exported['candidates'] if row['candidate_id'] not in planned)
    write_json(output / 'hypotheses.json', hypotheses)


def export_campaign(campaign: Path, output: Path, *, workspace: Path | None = None,
                    journal_path: Path | None = None, private_state: Path | None = None,
                    public_state: Path | None = None, operator: bool = False) -> Path:
    """Publish a complete, idempotent bundle outside all agent-accessible mounts."""
    campaign = campaign.resolve(strict=True)
    workspace = (workspace or campaign / '.run/agent-workspace').resolve(strict=True)
    agent = workspace / 'campaign'
    journal_path = (journal_path or campaign / '.run/search.sqlite3').resolve(strict=True)
    output = output.absolute()
    if output.resolve() != output:
        raise ValueError('Output must not follow symlinks')
    if output.is_relative_to(campaign / '.run'):
        raise ValueError('Archive must be outside the campaign .run directory; use campaign/exports')
    mounted_journal = campaign / '.run/agent-journal'
    if (output.is_relative_to(workspace) or output.is_relative_to(mounted_journal)
            or output.is_relative_to(campaign / '.run/model-traces')):
        raise ValueError('Archive must be outside the agent workspace and mounted journal directory')
    runtime = json.loads((campaign / 'runtime.json').read_text())
    metric = json.loads((campaign / 'metric/metric.json').read_text())
    journal = Journal(journal_path)
    exported = journal.export()
    status = exported['campaign']
    if status['running'] or not status['finalization']:
        raise ValueError('Expected a finalized campaign with no running measurements')
    batch = status['finalization']['batch_digest']
    identity = {'schema_version': 2, 'campaign': str(campaign), 'batch_digest': batch,
                'release_id': runtime['release_id'], 'metric_version': metric['version'],
                'visibility': 'operator_only' if operator else 'shareable'}
    if output.exists():
        manifest = output / 'manifest.json'
        if manifest.is_file():
            previous = json.loads(manifest.read_text())
            if (all(previous.get(key) == value for key, value in identity.items())
                    and all((output / name).is_file() for name in previous.get('files', []))
                    and previous.get('files') and previous.get('complete') is True):
                return output
        raise FileExistsError(output)
    if not operator and (private_state is not None or public_state is not None):
        raise ValueError('Closed evaluator states require --operator')
    if operator and runtime.get('public_required', False) and public_state is None:
        raise ValueError('Public evaluation state is required for the completion archive')
    private = None
    if operator and private_state is not None:
        records = [row for row in evaluation_records(private_state)
                   if row.get('batch_digest') == batch and matches_release(row, runtime, metric, 'private')]
        if len(records) != 1 or records[0].get('status') != 'complete':
            raise ValueError('Expected exactly one complete private evaluation for this frozen campaign')
        private = records[0]
    if operator and runtime.get('private_required', True) and private is None:
        raise ValueError('Private evaluation state is required before exporting completion')
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        scratch = Path(temporary)
        staged = scratch / 'artifacts'
        staged.mkdir(mode=0o700)
        bundle = finalist_bundle(agent, journal, batch, private, scratch)
        for root in (campaign, agent):
            for file in sorted(root.glob('*.md')):
                copy_artifact(file, staged / file.name)
        copy_artifact(campaign / 'runtime.json', staged / 'runtime.json')
        copy_directory(campaign / 'metric', staged / 'metric')
        for name in ('board', 'work', 'results'):
            if (agent / name).is_dir():
                copy_directory(agent / name, staged / name,
                               skip=ROUND_COPIES if name == 'board' else frozenset())
        # Tasks stopped before registration have no immutable journal snapshot.
        available = {row['candidate_id'] for row in exported['candidates'] if not row.get('snapshot_error')}
        for directory in sorted((agent / 'board/rounds').glob('round-*/*/candidate')):
            if directory.parent.name not in available:
                copy_directory(directory, staged / 'unfinished-implementations' /
                               directory.parent.parent.name / directory.parent.name)
        preparation = campaign / '.run/preparation.json'
        if preparation.is_file():
            copy_artifact(preparation, staged / 'preparation.json')
        if operator and (campaign / '.run/performance').is_dir():
            copy_directory(campaign / '.run/performance', staged / 'operator/performance')
        if operator and (campaign / '.run/model-traces').is_dir():
            copy_directory(campaign / '.run/model-traces', staged / 'operator/model-traces')
        write_json(staged / 'results/journal-export.json', exported)
        write_json(staged / 'finalists.json', bundle.model_dump(mode='json'))
        for candidate in bundle.candidates:
            materialize_candidate(candidate, staged / 'finalists' / candidate.id)
        write_hypotheses(agent, exported, staged)
        snapshots = write_snapshots(journal, staged / 'snapshots.zip', scratch)
        write_json(staged / 'snapshot-index.json', snapshots)
        if private:
            summary = evaluation_summary(private)
            scores = {row['candidate_id']: row['digest'] for row in summary['scores']}
            if (scores != {item.id: item.digest() for item in bundle.candidates}
                    or len(summary['scores']) != len(bundle.candidates)):
                raise ValueError('Private scores do not cover the frozen finalists')
            write_json(staged / 'final-evaluation.json', summary)
        elif operator:
            write_json(staged / 'final-evaluation.json', {
                'status': 'not_required', 'split': 'private', 'batch_digest': batch,
                'finalists': [item.id for item in bundle.candidates],
                'measurements': exported['measurements'],
            })
        if operator and public_state:
            registered = {row['candidate_id']: row['digest'] for row in exported['candidates']}
            covered = set()
            for record in evaluation_records(public_state):
                if not matches_release(record, runtime, metric, 'public'):
                    continue
                if any(registered.get(row['id']) != row['digest'] for row in record['candidates']):
                    continue
                digest = record['batch_digest']
                if not re.fullmatch(r'[0-9a-f]{64}', digest):
                    raise ValueError('Invalid public batch digest')
                write_json(staged / 'operator/public' / f'{digest}.json', evaluation_summary(record))
                if record.get('status') == 'complete':
                    covered.update((row['candidate_id'], row['digest']) for row in record.get('scores', [])
                                   if registered.get(row['candidate_id']) == row['digest'])
            expected = {(row['candidate_id'], row['digest']) for row in exported['measurements']
                        if row['comparison']['split'] == 'public' and row['state'] == 'succeeded'}
            if not expected.issubset(covered):
                raise ValueError('Public state is missing completed journal measurements')
        write_lineage(exported, bundle.model_dump(mode='json'), staged)
        write_score_curves(journal, metric, staged)
        (staged / 'archive.md').write_text(
            '# Артефакты кампании\n\n'
            f'Кампания: {campaign.name}. Финальный пакет: `{batch}`.\n\n'
            f'Доступ: {identity["visibility"]}. Private: '
            f'{"complete" if private else ("not_required" if operator else "not_exported")}.\n\n'
            '- `board/rounds/`: планы, результаты раундов, ревью и заметки.\n'
            '- `hypotheses.json`: все сохранённые гипотезы и изменения.\n'
            '- `snapshots.zip`, `snapshot-index.json`: неизменяемые снимки всех предложений; '
            'ошибки подготовки явно отмечены в индексе.\n'
            '- `finalists.json`, `finalists/`: точный финальный пакет и его исходники.\n'
            '- `results/journal-export.json`: история предложений и измерений train/public.\n'
            '- `lineage.svg`, `results/score-curves.json`: родословная и динамика score.\n'
            + ('- `final-evaluation.json`, `operator/public/`: полные сохранённые агрегатные '
               'метрики для оператора; `operator/model-traces/`: исходные модельные запросы и ответы, '
               'если сохранены.\n' if operator else '')
            + '\nРабочие копии снимков заменены архивом оригиналов. Сырые закрытые примеры, '
            'токены и несохранённые ответы моделей не входят в архив.\n'
        )
        files = [str(path.relative_to(staged)) for path in sorted(staged.rglob('*')) if path.is_file()]
        write_json(staged / 'manifest.json', {
            **identity, 'complete': True, 'private_status': 'complete' if private else (
                'not_required' if operator else 'not_exported'),
            'files': files,
            'proposals': len(exported['candidates']), 'snapshots_unavailable': sum(
                row['status'] == 'unavailable' for row in snapshots),
        })
        staged.rename(output)
    return output


def main() -> None:
    """Export shareable artifacts manually, or operator summaries after agent completion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--private-state', type=Path)
    parser.add_argument('--public-state', type=Path)
    parser.add_argument('--operator', action='store_true')
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    journal_path = args.journal or campaign / '.run/search.sqlite3'
    if args.output:
        output = args.output.absolute()
    else:
        finalization = Journal(journal_path).status()['finalization']
        if not finalization:
            parser.error('Campaign is not finalized')
        output = campaign / 'exports'
        if not args.operator:
            output /= 'shareable'
        output /= finalization['batch_digest']
    try:
        print(export_campaign(campaign, output, workspace=args.workspace, journal_path=journal_path,
                              private_state=args.private_state, public_state=args.public_state,
                              operator=args.operator))
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
