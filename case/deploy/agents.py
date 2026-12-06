"""Stage a current-campaign workspace and launch a constrained Hermes container."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
IGNORED = {'.git', '.run', '.results', '__pycache__', '.venv'}

if __package__:
    from .agent_access import OperatorAccess
    from .agent_journal import validate_journal_directory
    from .recover_public import pending_public_digests, recover_interrupted_public
    from .upload_limits import MAX_BODY_BYTES
else:
    from agent_access import OperatorAccess
    from agent_journal import validate_journal_directory
    from recover_public import pending_public_digests, recover_interrupted_public
    from upload_limits import MAX_BODY_BYTES


def forbidden_input(path):
    return (path.name.startswith('.env') or path.name in {'public.jsonl', 'private.jsonl'}
            or path.name.endswith(('.public.jsonl', '.private.jsonl')))


def validate_workspace(workspace, *, require_origin=True):
    """Reject repository checkouts, foreign campaigns, closed splits and linked host files."""
    allowed = {'arena', 'case', 'campaign', 'data', 'baselines', '.agent-origin.json'}
    if any(path.name not in allowed for path in workspace.iterdir()):
        raise ValueError('Only a staged single-campaign workspace may be mounted')
    scopes = {
        'case': {'README.md', 'agents', 'metric', 'ways'}, 'case/ways': {'baseline'},
        'arena': {'common', 'prompts', 'evaluator', 'README.md', 'AGENTS.md'},
        'data': {'train.jsonl', 'evaluation.arena.jsonl'},
        'campaign': {'campaign.md', 'preparation.md', 'runtime.json', 'metric', '.run',
                     'board', 'work', 'results', 'selection.md', 'report.md', 'finalists.json'},
        'campaign/.run': {'preparation.json'},
    }
    for name, children in scopes.items():
        directory = workspace / name
        if directory.exists() and any(path.name not in children for path in directory.iterdir()):
            raise ValueError(f'Unexpected data or another campaign in {name}')
    for path in workspace.rglob('*'):
        relative = path.relative_to(workspace)
        hidden = {'.git', '.results', '.venv'} & set(relative.parts)
        if path.is_symlink() or forbidden_input(path) or hidden:
            raise ValueError(f'Host links, secrets and raw closed splits are forbidden: {path.name}')
    runtime = json.loads((workspace / 'campaign/runtime.json').read_text())
    seed = runtime.get('seed', 42)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Campaign seed must be an integer in [0, 2**32)')
    marker = workspace / '.agent-origin.json'
    if not marker.exists():
        if require_origin:
            raise ValueError('Attest the legacy staged workspace before launching agents')
        return None
    origin = json.loads(marker.read_text())
    if origin['runtime'] != runtime:
        raise ValueError('Staged campaign conditions differ from its origin')
    return origin


def attest_workspace(campaign, workspace):
    """Bind an existing staged workspace to its operator-selected campaign without deleting work."""
    origin = validate_workspace(workspace, require_origin=False)
    campaign = campaign.resolve(strict=True)
    if origin and Path(origin['campaign']) != campaign:
        raise ValueError('The workspace belongs to another campaign')
    for name in ('runtime.json', 'campaign.md', 'preparation.md'):
        if (campaign / name).read_bytes() != (workspace / 'campaign' / name).read_bytes():
            raise ValueError('Workspace materials belong to different campaign conditions')
    source = {str(path.relative_to(campaign / 'metric')): path.read_bytes()
              for path in (campaign / 'metric').rglob('*') if path.is_file()
              and not (IGNORED & set(path.relative_to(campaign / 'metric').parts))}
    staged = {str(path.relative_to(workspace / 'campaign/metric')): path.read_bytes()
              for path in (workspace / 'campaign/metric').rglob('*') if path.is_file()}
    if source != staged:
        raise ValueError('The staged metric differs from its campaign')
    (workspace / '.agent-origin.json').write_text(json.dumps({
        'campaign': str(campaign), 'runtime': json.loads((campaign / 'runtime.json').read_text()),
    }) + '\n')


def copy_tree(source, destination, *, code_only=False):
    """Копирует разрешённое дерево без служебных каталогов и ссылок на внешние файлы."""
    for path in source.rglob('*'):
        if IGNORED & set(path.relative_to(source).parts):
            continue
        if path.is_symlink():
            raise ValueError(f'Symlink is not allowed in agent inputs: {path}')
        if forbidden_input(path):
            raise ValueError(f'Secrets and raw closed splits are not agent inputs: {path.name}')
        if code_only and path.suffix not in {'.py', '.md', '.yaml'}:
            continue
        if path.is_file():
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def stage(campaign, train, destination, evaluation=None):
    """Собирает рабочую копию одной кампании с открытыми данными и проверенными пакетами."""
    campaign = campaign.resolve()
    if destination.exists():
        raise ValueError('Workspace already exists; retain it for resume')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        workspace = Path(temporary) / 'workspace'
        workspace.mkdir()
        for name in ('common', 'prompts', 'evaluator'):
            copy_tree(ROOT / 'arena' / name, workspace / 'arena' / name)
        for name in ('README.md', 'AGENTS.md'):
            shutil.copyfile(ROOT / 'arena' / name, workspace / 'arena' / name)
        for name in ('agents', 'ways/baseline', 'metric'):
            copy_tree(ROOT / 'case' / name, workspace / 'case' / name, code_only=name == 'ways/baseline')
        shutil.copyfile(ROOT / 'case/README.md', workspace / 'case/README.md')
        # Копируем материалы только выбранной кампании, исключая операторское состояние.
        target = workspace / 'campaign'
        target.mkdir()
        for name in ('campaign.md', 'preparation.md', 'runtime.json'):
            shutil.copyfile(campaign / name, target / name)
        copy_tree(campaign / 'metric', target / 'metric')
        readiness = campaign / '.run/preparation.json'
        if readiness.is_file():
            (target / '.run').mkdir()
            shutil.copyfile(readiness, target / '.run/preparation.json')
        (workspace / 'data').mkdir()
        shutil.copyfile(train, workspace / 'data/train.jsonl')
        if evaluation is not None:
            shutil.copyfile(evaluation, workspace / 'data/evaluation.arena.jsonl')
        baselines = campaign / '.run/candidates'
        if baselines.is_dir():
            copy_tree(baselines, workspace / 'baselines')
        attest_workspace(campaign, workspace)
        workspace.rename(destination)
    return destination


def docker_command(args, access):
    """Формирует запуск контейнера с явными монтированиями и ограничениями ресурсов."""
    workspace = args.workspace.resolve(strict=True)
    journal = args.journal_dir.resolve(strict=True)
    origin = validate_workspace(workspace)
    assert origin is not None
    validate_journal_directory(journal)
    if journal != Path(origin['campaign']) / '.run/agent-journal':
        raise ValueError('The journal belongs to another campaign')
    if args.network != 'none':
        raise ValueError('Agent network must be none; use the fixed operator API gateways')
    if any(',' in str(path) for path in (workspace, journal, access.directory)):
        raise ValueError('Docker mount paths must not contain commas')
    # Права контейнера задаются монтированиями и отдельной сетью оператора.
    command = [
        'docker', 'run', '--rm', '--init', '--name', args.name,
        '--user', f'{os.getuid()}:{os.getgid()}', '--read-only', '--cap-drop', 'ALL',
        '--security-opt', 'no-new-privileges', '--pids-limit', '512',
        '--memory', args.memory, '--cpus', args.cpus, '--network', 'none',
        '--tmpfs', '/tmp:rw,nosuid,nodev,size=1g,mode=1777',
        '--mount', f'type=bind,src={workspace},dst=/workspace',
        '--mount', f'type=bind,src={access.directory},dst=/run/arena,readonly',
        '--mount', f'type=bind,src={journal},dst=/search',
        '--env', 'PYTHONPATH=/workspace:/workspace/arena:/opt/arena:/opt/hermes',
        '--env', 'HOME=/tmp/agent-home', '--env', 'HERMES_HOME=/tmp/hermes-home',
        '--workdir', '/workspace', '--entrypoint', '/opt/hermes/.venv/bin/python', args.image,
        '-m', 'case.agents.access_bridge', '--routes', '/run/arena/routes.json', '--',
        args.role, '--campaign', '/workspace/campaign',
        '--journal', '/search/search.sqlite3',
        '--credentials-file', '/run/arena/model-access.json',
    ]
    overlays = ['arena', 'case', 'data', 'baselines', 'campaign/metric', 'campaign/.run',
                'campaign/campaign.md', 'campaign/preparation.md', 'campaign/runtime.json', '.agent-origin.json']
    position = command.index('--workdir')
    mounts = []
    for name in overlays:
        if (workspace / name).exists():
            mounts.extend(['--mount', f'type=bind,src={workspace / name},dst=/workspace/{name},readonly'])
    for source, destination in [('agents', 'agents'), ('baseline', 'ways/baseline')]:
        mounts.extend(['--mount', (f'type=bind,src={access.directory / "source" / source},'
                       f'dst=/workspace/case/{destination},readonly')])
    command[position:position] = mounts
    seed = origin['runtime'].get('seed', 42)
    environment = {'AR12_SEED': str(seed), 'PYTHONHASHSEED': str(seed),
                   'PYTHONDONTWRITEBYTECODE': '1',
                   'ARENA_MAX_BUNDLE_BYTES': str(MAX_BODY_BYTES),
                   'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                   'NUMEXPR_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false',
                   'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}
    position = command.index('--workdir')
    command[position:position] = [item for key, value in environment.items() for item in ('--env', f'{key}={value}')]
    if args.train_url:
        command.extend(['--train-url', access.urls['train']])
    if args.public_url:
        command.extend(['--public-url', access.urls['public']])
    if args.assignment:
        command.extend(['--assignment', args.assignment])
    command.extend(['--round-size', str(args.round_size)])
    if args.private_config:
        command.extend(['--private-config', '/run/arena/campaign.json'])
    return command


def run_agents(args):
    """Run agents, close their gateways, then collect operator-only completion artifacts."""
    origin = validate_workspace(args.workspace)
    archive = args.role == 'orchestrator' and not args.print_command
    if archive:
        assert origin is not None
        if (args.private_config or origin['runtime'].get('private_required', True)) and args.private_state is None:
            raise ValueError('--private-state is required for the operator completion archive')
        if args.public_url and args.public_state is None:
            raise ValueError('--public-state is required to archive public diagnostics')
        if args.public_state is not None:
            repaired = recover_interrupted_public(
                args.public_state, Path(origin['campaign']) / '.run/recovery/public',
                origin['runtime']['release_id'], apply=True,
                pending=pending_public_digests(args.journal_dir / 'search.sqlite3'),
            )
            if repaired:
                print(f'Restored {len(repaired)} interrupted public evaluation(s); evidence backed up.', flush=True)
    with OperatorAccess(args, start=not args.print_command) as access:
        command = docker_command(args, access)
        if args.print_command:
            print(json.dumps(command))
        else:
            subprocess.run(command, check=True)
    if archive:
        assert origin is not None
        command = [str(ROOT / 'arena/.venv/bin/python'), '-m', 'case.deploy.export_campaign',
                   '--operator', '--campaign', origin['campaign'],
                   '--workspace', str(args.workspace.resolve()),
                   '--journal', str(args.journal_dir.resolve() / 'search.sqlite3')]
        for flag, value in [('private-state', args.private_state), ('public-state', args.public_state),
                            ('output', args.artifacts_output)]:
            if value is not None:
                command.extend([f'--{flag}', str(value.resolve())])
        subprocess.run(command, check=True, cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT / 'arena')})


def main():
    """Подготавливает рабочую копию или запускает агента с операторскими параметрами."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('stage')
    prepare.add_argument('--campaign', type=Path, required=True)
    prepare.add_argument('--train', type=Path, required=True)
    prepare.add_argument('--evaluation', type=Path)
    prepare.add_argument('--workspace', type=Path, required=True)
    attest = commands.add_parser('attest')
    attest.add_argument('--campaign', type=Path, required=True)
    attest.add_argument('--workspace', type=Path, required=True)
    launch = commands.add_parser('run')
    for name in ('workspace', 'credentials', 'journal-dir'):
        launch.add_argument(f'--{name}', type=Path, required=True)
    launch.add_argument('--config', type=Path)
    launch.add_argument('--role', choices=['prepare', 'orchestrator', 'researcher', 'reviewer'], default='orchestrator')
    launch.add_argument('--private-config', action='store_true')
    launch.add_argument('--train-url')
    launch.add_argument('--assignment')
    launch.add_argument('--round-size', type=int, default=3)
    launch.add_argument('--train-token', type=Path)
    launch.add_argument('--public-url')
    launch.add_argument('--public-token', type=Path)
    launch.add_argument('--private-token', type=Path)
    launch.add_argument('--private-state', type=Path, help='Operator-only private evaluator state')
    launch.add_argument('--public-state', type=Path, help='Operator-only public evaluator state')
    launch.add_argument('--artifacts-output', type=Path, help='Override the operator completion archive path')
    launch.add_argument('--image', required=True)
    launch.add_argument('--network', default='none', choices=['none'])
    launch.add_argument('--name', default='ar12-agents')
    launch.add_argument('--memory', default='8g')
    launch.add_argument('--cpus', default='4')
    launch.add_argument('--print-command', action='store_true')
    args = parser.parse_args()
    try:
        if args.command == 'stage':
            print(stage(args.campaign, args.train, args.workspace, args.evaluation))
        elif args.command == 'attest':
            attest_workspace(args.campaign, args.workspace)
            print(args.workspace)
        else:
            run_agents(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
