"""Check campaign routing in shell launchers without Docker, secrets or model calls."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def installation(tmp_path):
    """Создаёт минимальную установку с заглушкой оценщика вместо реального Docker."""
    deploy = tmp_path / 'case/deploy'
    deploy.mkdir(parents=True)
    shutil.copyfile(Path(__file__).parents[1] / 'e2e.sh', deploy / 'e2e.sh')
    interpreter = tmp_path / '.venv/bin/python'
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    stub = '''import json, os, sys
from pathlib import Path
Path(os.environ['CAPTURE']).write_text(json.dumps(sys.argv[1:]))
'''
    (deploy / 'arena.py').write_text(stub)
    evaluator = tmp_path / 'arena/.venv/bin/python'
    evaluator.parent.mkdir(parents=True)
    evaluator.write_text(f'#!{sys.executable}\n' + stub)
    evaluator.chmod(0o755)
    campaign = tmp_path / 'case/campaign/ar-12-first'
    run = campaign / '.run'
    run.mkdir(parents=True)
    (run / 'search.sqlite3').touch()
    (run / 'runner-image.txt').write_text('test-image')
    closed = tmp_path / 'closed'
    closed.mkdir()
    (run / 'closed-dir').write_text(str(closed))
    (campaign / 'runtime.json').write_text(json.dumps({
        'data_dir': 'first-data', 'release_id': 'first-release',
        'max_solutions': 18, 'finalists': 3, 'output_count': 1,
    }))
    env = dict(os.environ, AR12_CAMPAIGN='case/campaign/ar-12-first',
               AR12_BIND_HOST='127.0.0.1', CAPTURE=str(tmp_path / 'capture.json'))
    return tmp_path, env


def test_prepare_uses_selected_campaign_limit(installation):
    """Не подменяет first-кампанию и её лимит значениями старого e2e."""
    root, env = installation
    subprocess.run(['bash', 'case/deploy/e2e.sh', 'prepare'], cwd=root, env=env, check=True)
    args = json.loads((root / 'capture.json').read_text())
    assert args == ['--campaign', str(root / 'case/campaign/ar-12-first'),
                    'prepare-pilot', '--max-solutions', '18']


@pytest.mark.parametrize('split,port', [('public', '8767'), ('private', '8766')])
def test_closed_evaluators_use_same_campaign_conditions(installation, split, port):
    """Передаёт обоим закрытым оценщикам лимит, финалистов, release и метрику first."""
    root, env = installation
    subprocess.run(['bash', 'case/deploy/e2e.sh', split], cwd=root, env=env, check=True)
    args = json.loads((root / 'capture.json').read_text())
    for option, expected in [('--max-solutions', '18'), ('--finalists', '3'),
                             ('--winners', '1'), ('--release-id', 'first-release'),
                             ('--port', port), ('--dataset', str(root / f'closed/{split}.jsonl')),
                             ('--metric', str(root / 'case/campaign/ar-12-first/metric'))]:
        assert args[args.index(option) + 1] == expected


@pytest.mark.parametrize('round_size', [None, 2])
def test_agent_launcher_uses_no_network_and_only_the_journal_directory(installation, round_size):
    root, env = installation
    if round_size is not None:
        path = root / 'case/campaign/ar-12-first/runtime.json'
        path.write_text(json.dumps({**json.loads(path.read_text()), 'round_size': round_size}))
    run = root / 'case/campaign/ar-12-first/.run'
    (run / 'agent-journal').mkdir()
    (run / 'agent-journal/search.sqlite3').touch()
    (run / 'agent-workspace').mkdir()
    (run / 'submit-token').write_text('synthetic')
    for split in ('public', 'private'):
        (root / f'closed/{split}').mkdir()
        (root / f'closed/{split}/submit-token').write_text('synthetic')
    (root / 'case/deploy/agents.py').write_text((root / 'case/deploy/arena.py').read_text())
    fake_bin = root / 'bin'
    fake_bin.mkdir()
    (fake_bin / 'docker').write_text('#!/bin/sh\nexit 0\n')
    (fake_bin / 'docker').chmod(0o700)
    credentials = root / 'model.json'
    credentials.write_text('{}')
    subprocess.run(['bash', 'case/deploy/e2e.sh', 'run', str(credentials)],
                   cwd=root, env={**env, 'PATH': str(fake_bin) + os.pathsep + env['PATH']}, check=True)
    args = json.loads((root / 'capture.json').read_text())
    assert args[0] == 'run'
    assert args[args.index('--network') + 1] == 'none'
    assert args[args.index('--journal-dir') + 1] == str(run / 'agent-journal')
    assert args[args.index('--round-size') + 1] == str(round_size or 3)


def test_legacy_run_directory_is_rejected_before_model_access(installation):
    root, env = installation
    credentials = root / 'model.json'
    credentials.write_text('{}')
    result = subprocess.run(['bash', 'case/deploy/e2e.sh', 'run', str(credentials)],
                            cwd=root, env=env, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert 'isolate the shared journal' in result.stderr
    assert not (root / 'capture.json').exists()
