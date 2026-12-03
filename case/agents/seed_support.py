"""Shared deterministic startup for training launchers and Python descendants."""

import hashlib
import importlib
import inspect
import itertools
import json
import os
import random
import re
import subprocess
from functools import wraps
from pathlib import Path

DEFAULT_SEED = 42
THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')


def campaign_seed(config: dict) -> int:
    seed = config.get('seed', DEFAULT_SEED)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Campaign seed must be an integer in [0, 2**32)')
    return seed


def derived_seed(seed: int, role: str, task: str) -> int:
    """Do not allocate from a shared RNG whose order depends on worker scheduling."""
    payload = json.dumps([seed, role, task], ensure_ascii=False, separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], 'big')


def process_environment(seed: int, *, base=None) -> dict[str, str]:
    campaign_seed({'seed': seed})
    return {**(os.environ if base is None else base), **dict.fromkeys(THREAD_ENV, '1'),
            'AR12_SEED': str(seed), 'PYTHONHASHSEED': str(seed),
            'PYTHONDONTWRITEBYTECODE': '1',
            'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'TOKENIZERS_PARALLELISM': 'false'}


def training_environment(seed: int, *, base=None) -> dict[str, str]:
    """Seed normal Python descendants too, rather than only the first training process."""
    env = process_environment(seed, base=base)
    root = Path(__file__).resolve().parents[2]
    hook = Path(__file__).with_name('seeded_site')
    paths = [str(hook), str(root), *env.get('PYTHONPATH', '').split(os.pathsep)]
    env.update(AR12_SEEDED_EXECUTION='1',
               PYTHONPATH=os.pathsep.join(dict.fromkeys(path for path in paths if path)))
    return env


def seed_libraries(seed: int, *, independent_defaults: bool = False) -> None:
    """Seed installed ML libraries before loading user training code."""
    random.seed(seed)
    if independent_defaults:
        original_seed = getattr(random.Random.seed, '_ar12_original', random.Random.seed)
        counter = itertools.count()

        def instance_seed(self, a=None, version=2):
            value = derived_seed(seed, 'python.Random', str(next(counter))) if a is None else a
            return original_seed(self, value, version)

        vars(instance_seed)['_ar12_original'] = original_seed
        random.Random.seed = instance_seed
        random.seed = random._inst.seed
    try:
        np = importlib.import_module('numpy')
    except ModuleNotFoundError as error:
        if error.name != 'numpy':
            raise
    else:
        np.random.seed(seed)
        if independent_defaults:
            original = getattr(np.random.default_rng, '_ar12_original', np.random.default_rng)
            sequence = np.random.SeedSequence(seed)

            def default_rng(seed=None):
                return original(sequence.spawn(1)[0] if seed is None else seed)

            vars(default_rng)['_ar12_original'] = original
            np.random.default_rng = default_rng
    try:
        torch = importlib.import_module('torch')
    except ModuleNotFoundError as error:
        if error.name != 'torch':
            raise
    else:
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False


def seed_children(seed: int) -> None:
    """Preserve the task seed through subprocess env overrides; reject Python startup bypass flags."""
    original = getattr(subprocess.Popen.__init__, '_ar12_original', subprocess.Popen.__init__)
    signature = inspect.signature(original)

    @wraps(original)
    def initialize(self, args, *positional, **kwargs):
        bound = signature.bind(self, args, *positional, **kwargs)
        bound.arguments['env'] = training_environment(seed, base=bound.arguments.get('env'))
        command = list(args) if isinstance(args, (list, tuple)) else [args]
        executable = bound.arguments.get('executable') or command[0]
        if re.fullmatch(r'python(?:\d+(?:\.\d+)*)?', Path(os.fsdecode(executable)).name):
            for value in command[1:]:
                option = os.fsdecode(value)
                if option in {'-c', '-m', '-'} or not option.startswith('-'):
                    break
                if set(option[1:]) <= set('bBdEhiIOPqRsStuUvVx') and set(option[1:]) & set('IES'):
                    raise ValueError('Seeded Python children cannot use -I, -E or -S')
        return original(*bound.args, **bound.kwargs)

    vars(initialize)['_ar12_original'] = original
    subprocess.Popen.__init__ = initialize

