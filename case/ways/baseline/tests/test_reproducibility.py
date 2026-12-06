"""Check seeded ML execution across independent Python processes, without dataset training."""

import json
import subprocess
import sys

import pytest


def test_seeded_numpy_and_torch_training_are_repeatable_across_processes(tmp_path):
    pytest.importorskip('torch')
    script = tmp_path / 'fit.py'
    script.write_text('''import json
import numpy as np
import torch
from case.ways.baseline.calibration import SEED
model = torch.nn.Linear(3, 1)
data = torch.randn(8, 3)
target = torch.randn(8, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(3):
    optimizer.zero_grad()
    ((model(data) - target) ** 2).mean().backward()
    optimizer.step()
child = __import__('subprocess').check_output([__import__('sys').executable, '-c',
    'import numpy as np; print(np.random.default_rng().normal(size=3).tolist())'], text=True)
print(json.dumps({'seed': SEED, 'numpy': np.random.rand(3).tolist(),
                  'generator': np.random.default_rng().normal(size=3).tolist(),
                  'explicit_generator': np.random.default_rng(seed=123).normal(size=3).tolist(),
                  'child': child,
                  'weights': model.weight.detach().tolist(),
                  'threads': torch.get_num_threads(),
                  'deterministic': torch.are_deterministic_algorithms_enabled()}))
''')
    command = [sys.executable, '-m', 'case.agents.reproducibility', '--seed', '17', '--', str(script)]
    first = subprocess.check_output(command, text=True)
    assert subprocess.check_output(command, text=True) == first
    result = json.loads(first)
    assert result['seed'] == 17
    assert result['threads'] == 1
    assert result['deterministic'] is True
    command[4] = '18'
    changed = subprocess.check_output(command, text=True)
    assert changed != first
    assert json.loads(changed)['explicit_generator'] == result['explicit_generator']
