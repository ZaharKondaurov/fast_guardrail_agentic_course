"""Seeded campaign settings must survive scheduling changes and restarts."""

import json
import os
import subprocess
import sys

import pytest

from case.agents.reproducibility import (
    campaign_seed,
    derived_seed,
    pin_settings,
    process_environment,
)


@pytest.mark.parametrize('seed', [True, -1, 2**32, '42', None])
def test_invalid_campaign_seed_is_rejected(seed):
    with pytest.raises(ValueError, match='seed'):
        campaign_seed({'seed': seed})


def test_task_seeds_depend_on_identity_not_completion_order():
    assert campaign_seed({}) == 42
    first = {task: derived_seed(123, 'researcher', task) for task in ['one', 'two']}
    second = {task: derived_seed(123, 'researcher', task) for task in ['two', 'one']}
    assert first == second
    assert first['one'] != first['two']
    assert first['one'] != derived_seed(124, 'researcher', 'one')


def test_resume_rejects_changed_seed_and_execution_conditions(tmp_path):
    settings = {'seed': 123, 'round_size': 3, 'model': 'fixed'}
    pin_settings(tmp_path, settings)
    pin_settings(tmp_path, settings)
    for key, value in [('seed', 124), ('round_size', 2), ('model', 'other')]:
        with pytest.raises(ValueError, match='differ'):
            pin_settings(tmp_path, {**settings, key: value})
    assert json.loads((tmp_path / 'reproducibility.json').read_text()) == settings


def test_seeded_python_is_repeatable_across_clean_processes():
    command = [sys.executable, '-m', 'case.agents.reproducibility', '--seed', '123', '--',
               '-c', ('import random; print([random.random() for _ in range(4)]); '
                      'print(list({"apple", "banana", "cherry"}))')]
    first = subprocess.check_output(command, text=True)
    second = subprocess.check_output(command, text=True)
    assert first == second
    command[4] = '124'
    assert subprocess.check_output(command, text=True) != first


def test_environment_is_explicit_and_does_not_mutate_parent():
    before = dict(os.environ)
    env = process_environment(17)
    assert env['PYTHONHASHSEED'] == env['AR12_SEED'] == '17'
    assert env['PYTHONDONTWRITEBYTECODE'] == '1'
    assert env['OMP_NUM_THREADS'] == env['OPENBLAS_NUM_THREADS'] == '1'
    assert dict(os.environ) == before
