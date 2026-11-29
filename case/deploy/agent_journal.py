"""Keep the shared journal in a directory that contains no operator artifacts."""

import argparse
import fcntl
import json
import os
import sqlite3
from contextlib import ExitStack
from pathlib import Path

ALLOWED = {'search.sqlite3', 'search.sqlite3-journal', 'search.sqlite3-wal', 'search.sqlite3-shm'}


def validate_journal_directory(directory):
    if not (directory / 'search.sqlite3').is_file():
        raise ValueError('Missing isolated search.sqlite3')
    if any(path.name not in ALLOWED or path.is_symlink() or not path.is_file()
           for path in directory.iterdir()):
        raise ValueError('Agent journal directory must contain only SQLite files, never the operator .run')


def isolate_journal(run):
    """Offline, atomic migration; the old pathname remains a compatible symlink."""
    run = run.resolve()
    old = run / 'search.sqlite3'
    if not old.is_file():
        raise ValueError('Prepare the canonical journal before isolating it')
    directory = run / 'agent-journal'
    directory.mkdir(mode=0o700, exist_ok=True)
    target = directory / 'search.sqlite3'
    if old.is_symlink():
        if old.resolve() != target:
            raise ValueError('Unexpected canonical journal symlink')
        validate_journal_directory(directory)
        return directory
    if target.exists():
        raise ValueError('Two journal locations exist; resolve them before starting agents')
    with ExitStack() as stack:
        controller = run / 'agent-workspace/campaign/board/rounds/controller.lock'
        if controller.exists():
            lock = stack.enter_context(controller.open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError('Stop the campaign controller before isolating its journal') from error
        connection = sqlite3.connect(str(old), timeout=0)
        stack.callback(connection.close)
        if connection.execute('PRAGMA journal_mode').fetchone()[0] == 'wal':
            raise ValueError('Stop services and checkpoint WAL before journal isolation')
        connection.execute('BEGIN EXCLUSIVE')
        stack.callback(connection.rollback)
        if any(json.loads(row[0])['state'] == 'running'
               for row in connection.execute('SELECT record FROM measurements')):
            raise ValueError('Finish running evaluations before moving the shared journal')
        # Keep the database inode and atomically replace its legacy pathname.
        link = run / '.search.sqlite3-link'
        if link.exists() or link.is_symlink():
            raise ValueError('A journal migration is already pending')
        os.link(old, target)
        try:
            link.symlink_to('agent-journal/search.sqlite3')
            os.replace(link, old)
        except BaseException:
            target.unlink()
            link.unlink(missing_ok=True)
            raise
    validate_journal_directory(directory)
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    print(isolate_journal(parser.parse_args().run_dir))
