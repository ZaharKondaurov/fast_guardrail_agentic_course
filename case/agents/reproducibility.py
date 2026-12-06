"""Campaign seed contract and an isolated launcher for seeded training programs."""

import argparse
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from case.agents.seed_support import (
    DEFAULT_SEED,
    THREAD_ENV,
    campaign_seed,
    derived_seed,
    process_environment,
    seed_libraries,
    training_environment,
)

__all__ = ['DEFAULT_SEED', 'THREAD_ENV', 'campaign_seed', 'derived_seed', 'pin_settings', 'process_environment', 'seed_libraries', 'training_environment']


def pin_settings(directory: Path, settings: dict) -> None:
    """Refuse to resume a campaign under different random or scheduling settings."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'reproducibility.json'
    with TemporaryDirectory(dir=directory) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + '\n')
        try:
            os.link(staged, path)
        except FileExistsError:
            if path.is_symlink() or json.loads(path.read_text()) != settings:
                raise ValueError('Reproducibility settings differ; start a separate campaign') from None


def main() -> None:
    """Restart Python with its hash seed set, then seed libraries and execute user code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--initialized', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    seed = campaign_seed({'seed': args.seed})
    if os.environ.get('AR12_SEEDED_EXECUTION') == '1' and str(seed) != os.environ.get('AR12_SEED'):
        parser.error('The controller owns the task seed; it cannot be overridden')
    command = args.command
    if command[:1] == ['--']:
        command = command[1:]
    if not command:
        parser.error('Expected a script, -m module or -c code')
    if not args.initialized:
        os.execve(sys.executable, [sys.executable, '-m', 'case.agents.reproducibility',
                                  '--seed', str(seed), '--initialized', '--', *command],
                  training_environment(seed))
    seed_libraries(seed, independent_defaults=True)
    if command[0] in {'-m', '-c'}:
        if len(command) < 2:
            parser.error('Expected a module or code after -m/-c')
        sys.argv = command[1:]
        if command[0] == '-m':
            runpy.run_module(command[1], run_name='__main__', alter_sys=True)
        else:
            exec(compile(command[1], '<seeded-command>', 'exec'),  # noqa: S102 -- explicit Python -c launcher.
                 {'__name__': '__main__'})
    else:
        sys.argv = command
        sys.path.insert(0, str(Path(command[0]).resolve().parent))
        runpy.run_path(command[0], run_name='__main__')


if __name__ == '__main__':
    main()
