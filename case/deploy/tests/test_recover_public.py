"""Retry only interrupted public work, preserving scores, snapshots, locks and evidence."""

import fcntl
import json

import pytest

from case.deploy.recover_public import recover_interrupted_public


@pytest.fixture
def interrupted(tmp_path):
    state = tmp_path / 'public-state'
    public = state / ('a' * 64) / 'public'
    batch = public / ('b' * 64)
    cache = public / 'candidate-results' / ('c' * 64)
    batch.mkdir(parents=True)
    cache.mkdir(parents=True)
    record = {'status': 'failed', 'failure': 'interrupted', 'release_id': 'release',
              'batch_digest': batch.name, 'candidates': [{'id': 'candidate', 'digest': cache.name}]}
    (batch / 'record.json').write_text(json.dumps(record))
    (cache / 'result.json').write_text('{"status":"running"}')
    (cache / 'details.json').write_text('{"examples":["partial evidence"]}')
    for path in [batch / 'execution.lock', cache / 'execution.lock', public / 'reservation.lock']:
        path.touch()
    return state, tmp_path / 'archive', batch, cache


def test_dry_run_and_recovery_preserve_evidence_without_replacing_lock_files(interrupted):
    state, archive, batch, cache = interrupted
    original = (batch / 'record.json').read_bytes()
    partial = (cache / 'details.json').read_bytes()
    lock_inode = (cache / 'execution.lock').stat().st_ino
    assert len(recover_interrupted_public(state, archive, 'release')) == 1
    assert (batch / 'record.json').exists() and not archive.exists()
    result = recover_interrupted_public(state, archive, 'release', apply=True)
    assert len(result) == 1 and not (batch / 'record.json').exists()
    assert not (cache / 'result.json').exists() and not (cache / 'details.json').exists()
    backup = next(archive.rglob('manifest.json')).parent
    assert (backup / 'evaluation/record.json').read_bytes() == original
    assert (backup / 'candidate-cache/details.json').read_bytes() == partial
    assert (cache / 'execution.lock').stat().st_ino == lock_inode
    assert recover_interrupted_public(state, archive, 'release', apply=True) == []


@pytest.mark.parametrize(('status', 'failure'), [('complete', None), ('running', None),
                                               ('failed', 'solver_failure')])
def test_other_results_are_never_reset(interrupted, status, failure):
    state, archive, batch, _ = interrupted
    path = batch / 'record.json'
    record = json.loads(path.read_text())
    record.update(status=status, failure=failure)
    path.write_text(json.dumps(record))
    before = path.read_bytes()
    assert recover_interrupted_public(state, archive, 'release', apply=True) == []
    assert path.read_bytes() == before and not archive.exists()


def test_finished_candidate_score_is_reused_when_only_batch_completion_was_lost(interrupted):
    state, archive, batch, cache = interrupted
    (cache / 'result.json').write_text('{"status":"complete","score":{"score":0.8}}')
    before = (cache / 'result.json').read_bytes()
    result = recover_interrupted_public(state, archive, 'release', apply=True)
    assert result[0]['reuse_completed_candidate'] is True
    assert (cache / 'result.json').read_bytes() == before
    assert (cache / 'details.json').exists() and not (batch / 'record.json').exists()


def test_active_evaluation_and_foreign_release_are_not_touched(interrupted):
    state, archive, batch, cache = interrupted
    with pytest.raises(ValueError, match='another release'):
        recover_interrupted_public(state, archive, 'other', apply=True)
    with (cache / 'execution.lock').open('a+b') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='still active'):
            recover_interrupted_public(state, archive, 'release', apply=True)
    assert (batch / 'record.json').exists() and not archive.exists()


def test_interruption_before_candidate_started_can_be_retried(interrupted):
    state, archive, batch, cache = interrupted
    for p in cache.iterdir():
        p.unlink()
    cache.rmdir()
    assert len(recover_interrupted_public(state, archive, 'release', apply=True)) == 1
    assert not (batch / 'record.json').exists()


def test_more_than_five_retries_are_rejected(interrupted):
    state, archive, batch, _ = interrupted
    (archive / batch.parent.parent.name / batch.name / '000005').mkdir(parents=True)
    with pytest.raises(ValueError, match='five technical retries'):
        recover_interrupted_public(state, archive, 'release', apply=True)
    assert (batch / 'record.json').exists()


def test_evaluations_already_recorded_as_terminal_in_the_journal_are_not_reset(interrupted):
    state, archive, batch, _ = interrupted
    assert recover_interrupted_public(state, archive, 'release', apply=True, pending=set()) == []
    assert (batch / 'record.json').exists() and not archive.exists()
