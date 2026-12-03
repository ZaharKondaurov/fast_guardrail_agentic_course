"""Operator-only retry preparation for public evaluations interrupted before a score existed."""

import argparse
import fcntl
import json
import re
import shutil
import sqlite3
from contextlib import ExitStack
from pathlib import Path

HEX = re.compile(r'[0-9a-f]{64}')
MAX_RECOVERIES = 5


def load(path):
    return json.loads(path.read_text())


def pending_public_digests(journal: Path):
    with sqlite3.connect(journal.resolve(strict=True).as_uri() + '?mode=ro', uri=True) as db:
        rows = [json.loads(row[0]) for row in db.execute('SELECT record FROM measurements')]
    return {row['digest'] for row in rows
            if row['state'] == 'running' and row['comparison']['split'] == 'public'}


def recover_interrupted_public(state: Path, archive: Path, release_id: str, *, apply=False, pending=None):
    recovered = []
    if not state.exists():
        return recovered
    if state.is_symlink() or archive.is_symlink():
        raise ValueError('Public recovery paths cannot be symlinks')
    for public in sorted(state.glob('*/public')):
        if not HEX.fullmatch(public.parent.name):
            continue
        if public.is_symlink() or public.parent.is_symlink():
            raise ValueError('Public state must not follow symlinks')
        for path in sorted(public.glob('*/record.json')):
            if not HEX.fullmatch(path.parent.name):
                continue
            record = load(path)
            if record.get('status') != 'failed' or record.get('failure') != 'interrupted':
                continue
            if record.get('release_id') != release_id:
                raise ValueError('Interrupted public evaluation belongs to another release')
            if record.get('batch_digest') != path.parent.name or path.is_symlink() or path.parent.is_symlink():
                raise ValueError('Interrupted public batch identity is invalid')
            candidates = record.get('candidates') or []
            if (len(candidates) != 1 or not HEX.fullmatch(candidates[0].get('digest', ''))
                    or not re.fullmatch(r'[A-Za-z0-9_.-]+', candidates[0].get('id', ''))):
                raise ValueError('Invalid interrupted public candidate')
            candidate = candidates[0]
            if pending is not None and candidate['digest'] not in pending:
                continue
            cache = public / 'candidate-results' / candidate['digest']
            if cache.is_symlink() or cache.parent.is_symlink():
                raise ValueError('Public candidate cache must not follow symlinks')
            destination = archive / public.parent.name / path.parent.name
            sequence = 1 + max((int(p.name) for p in destination.glob('*') if p.name.isdigit()), default=0)
            if sequence > MAX_RECOVERIES:
                raise ValueError('Interrupted public evaluation exceeded five technical retries')
            entry = {'batch_digest': path.parent.name, 'candidate_id': candidate['id'],
                     'candidate_digest': candidate['digest'], 'release_id': release_id,
                     'attempt': sequence, 'archive': str(destination / f'{sequence:06d}')}
            if not apply:
                recovered.append(entry)
                continue
            with ExitStack() as stack:
                locks = [public / 'reservation.lock', path.parent / 'execution.lock']
                if cache.is_dir():
                    locks.append(cache / 'execution.lock')
                for lock_path in locks:
                    if not lock_path.parent.is_dir() or lock_path.is_symlink():
                        raise ValueError('Missing or unsafe public recovery lock')
                    lease = stack.enter_context(lock_path.open('a+b'))
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as error:
                        raise RuntimeError('Public evaluation is still active; recovery refused') from error
                if load(path) != record:
                    raise RuntimeError('Public evaluation changed during recovery')
                cached = load(cache / 'result.json') if (cache / 'result.json').exists() else None
                if cached is not None and cached.get('status') not in {'running', 'failed', 'complete'}:
                    raise ValueError('Unknown public candidate cache state')
                backup = Path(entry['archive'])
                backup.mkdir(parents=True, mode=0o700)
                # Back up before removing anything. Leave all execution.lock
                # inodes in place so live evaluators keep using the same locks.
                shutil.copytree(path.parent, backup / 'evaluation')
                if cache.exists():
                    shutil.copytree(cache, backup / 'candidate-cache')
                entry['reuse_completed_candidate'] = bool(cached and cached.get('status') == 'complete')
                (backup / 'manifest.json').write_text(json.dumps(entry, indent=2) + '\n')
                if not entry['reuse_completed_candidate']:
                    for filename in ['result.json', 'details.json']:
                        (cache / filename).unlink(missing_ok=True)
                # Deleting only the interrupted batch record lets the identical
                # submission proceed. Candidate, profile, journal and completed
                # evaluations are not modified; old details remain in backup.
                path.unlink()
                recovered.append(entry)
    return recovered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--apply', action='store_true', help='Back up interrupted evidence and enable identical retry')
    args = parser.parse_args()
    campaign = args.campaign.resolve(strict=True)
    config = load(campaign / 'runtime.json')
    closed = Path((campaign / '.run/closed-dir').read_text().strip())
    result = recover_interrupted_public(closed / 'public', campaign / '.run/recovery/public',
                                        config['release_id'], apply=args.apply,
                                        pending=pending_public_digests(campaign / '.run/agent-journal/search.sqlite3'))
    print(json.dumps({'applied': args.apply, 'evaluations': result}, indent=2))


if __name__ == '__main__':
    main()
