"""Each evaluator receives one dataset and cannot use Docker to bypass that boundary."""

import base64
import json
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from evaluator.runner import DockerRunner

from case.deploy.arena import serve
from case.deploy.benchmark import validate_performance_directory
from case.deploy.isolated_service import require_isolation
from case.deploy.isolation import ROOT, launch, sandbox_command
from case.deploy.runner_proxy import RunnerBroker, RunnerPolicy

IMAGE = 'sha256:' + 'a' * 64


@pytest.fixture
def inputs(tmp_path):
    datasets = tmp_path / 'datasets'
    datasets.mkdir()
    for split in ('train', 'public', 'private'):
        (datasets / f'{split}.jsonl').write_text(f'{split} secret')
    state = tmp_path / 'state/public'
    state.mkdir(parents=True)
    metric = tmp_path / 'metric'
    metric.mkdir()
    journal = tmp_path / 'campaign/search.sqlite3'
    journal.parent.mkdir()
    journal.touch()
    return datasets, state, metric, journal


@pytest.mark.parametrize('split', ['train', 'public', 'private'])
def test_mounts_contain_only_the_selected_split(inputs, split):
    datasets, state, metric, journal = inputs
    command = sandbox_command(
        dataset=datasets / f'{split}.jsonl', state=state, metric=metric,
        journal=journal, token=None, slots=None, stop_evidence=None,
        client=state / 'docker', proxy=state / 'runner.sock',
        http_socket=state / 'http.sock', command=['python', '-m', 'test'], env={},
    )
    sources = [command[index + 1] for index, flag in enumerate(command) if flag in {'--bind', '--ro-bind'}]
    assert str(datasets / f'{split}.jsonl') in sources
    assert str(datasets) not in sources
    assert all(str(datasets / f'{other}.jsonl') not in sources
               for other in ('train', 'public', 'private') if other != split)
    assert str(journal) in sources and str(journal.parent) not in sources
    extension = str(ROOT / 'case/evaluation')
    assert extension in sources
    assert command[command.index(extension) - 1] == '--ro-bind'
    assert str(ROOT / 'case') not in sources
    assert '--unshare-all' in command and '--share-net' not in command
    assert '/var/run/docker.sock' not in sources
    assert '--clearenv' in command


@pytest.mark.parametrize('split', ['train', 'public', 'private'])
def test_only_train_can_write_the_shared_performance_profiles(inputs, split):
    datasets, state, metric, journal = inputs
    profiles = state.parent / 'performance'
    profiles.mkdir()
    command = sandbox_command(dataset=datasets / f'{split}.jsonl', state=state,
        metric=metric, journal=journal, token=None, slots=None, stop_evidence=None,
        client=state / 'docker', proxy=state / 'runner.sock', http_socket=state / 'http.sock',
        command=['python', '-m', 'test'], env={}, performance_state=profiles, split=split)
    position = command.index(str(profiles))
    assert command[position - 1] == ('--bind' if split == 'train' else '--ro-bind')
    assert str(datasets) not in command


def test_profile_mount_cannot_expose_a_shared_directory_or_other_operator_files(tmp_path):
    directory = tmp_path / 'performance'
    directory.mkdir(mode=0o755)
    with pytest.raises(ValueError, match='only to its owner'):
        validate_performance_directory(directory)
    directory.chmod(0o700)
    (directory / 'train.jsonl').write_text('private operator input')
    with pytest.raises(ValueError, match='only this campaign profiles'):
        validate_performance_directory(directory)


def runner_command(candidate, name=None):
    return [
        'run', '--name', name or f'arena-runner-{uuid.uuid4()}', '--rm', '--interactive',
        '--init', '--user', '10001:10001', '--read-only', '--cap-drop', 'ALL',
        '--security-opt', 'no-new-privileges', '--pids-limit', '128', '--memory', '2g',
        '--cpus', '2', '--network', 'none', '--log-driver', 'none', '--workdir', '/tmp',
        '--tmpfs', '/tmp:rw,noexec,nosuid,nodev,size=128m,uid=10001,gid=10001',
        '--mount', f'type=bind,src={candidate},dst=/candidate,readonly', IMAGE,
    ]


def test_proxy_accepts_only_own_candidate_snapshots(inputs):
    _, state, _, _ = inputs
    candidate = state / 'candidates' / ('b' * 64) / (('a' * 64) + '-one') / 'candidate'
    candidate.mkdir(parents=True)
    policy = RunnerPolicy(state, IMAGE)
    command = runner_command(candidate)
    policy.validate(command)
    policy.validate(['rm', '--force', command[2]])
    with pytest.raises(ValueError):
        policy.validate(['rm', '--force', 'another-evaluator-container'])


@pytest.mark.parametrize(('allow_performance', 'count'), [(False, 100), (True, 99)])
def test_closed_brokers_cannot_run_benchmarks_and_train_requires_100_inputs(inputs, monkeypatch,
                                                                        allow_performance, count):
    _, state, _, _ = inputs
    candidate = state / 'evaluations' / ('c' * 64) / 'package-one/candidate'
    candidate.mkdir(parents=True)
    policy = RunnerPolicy(state, IMAGE, allow_performance=allow_performance)
    broker = SimpleNamespace(policy=policy)
    payload = {'input': json.dumps(['train'] * count), 'uses_model': False,
               'parameters': {'ar12_performance': 'ar12-train-performance-v1'}}
    message = {'argv': runner_command(candidate),
               'input': base64.b64encode(json.dumps(payload).encode()).decode()}
    process = Mock(side_effect=AssertionError('Rejected requests must not start Docker'))
    monkeypatch.setattr('case.deploy.runner_proxy.subprocess.Popen', process)
    with pytest.raises(ValueError):
        RunnerBroker.execute(broker, message)
    process.assert_not_called()


@pytest.mark.parametrize('attack', ['foreign', 'extra_mount', 'socket', 'network', 'image', 'privileged'])
def test_proxy_rejects_host_files_and_docker_escape_routes(inputs, attack):
    datasets, state, _, _ = inputs
    candidate = state / 'evaluations' / ('c' * 64) / 'package-one/candidate'
    candidate.mkdir(parents=True)
    command = runner_command(candidate)
    if attack == 'foreign':
        command[-2] = f'type=bind,src={datasets},dst=/candidate,readonly'
    elif attack == 'extra_mount':
        command[-1:-1] = ['--mount', f'type=bind,src={datasets},dst=/secret,readonly']
    elif attack == 'socket':
        command[-2] = 'type=bind,src=/var/run/docker.sock,dst=/candidate,readonly'
    elif attack == 'network':
        command[command.index('--network') + 1] = 'host'
    elif attack == 'image':
        command[-1] = 'arbitrary-image:latest'
    else:
        command.insert(1, '--privileged')
    with pytest.raises(ValueError):
        RunnerPolicy(state, IMAGE).validate(command)


def test_proxy_rejects_symlinks_outside_own_state(inputs):
    datasets, state, _, _ = inputs
    candidate = state / 'candidates' / ('d' * 64) / (('a' * 64) + '-one') / 'candidate'
    candidate.parent.mkdir(parents=True)
    candidate.symlink_to(datasets, target_is_directory=True)
    with pytest.raises(ValueError):
        RunnerPolicy(state, IMAGE).validate(runner_command(candidate))


def test_proxy_does_not_allow_mounting_own_raw_dataset_or_reports(inputs):
    _, state, _, _ = inputs
    for directory in (state, state / 'details', state / 'evaluations' / ('e' * 64)):
        directory.mkdir(exist_ok=True, parents=True)
        with pytest.raises(ValueError):
            RunnerPolicy(state, IMAGE).validate(runner_command(directory))


def test_proxy_accepts_the_actual_arena_runner_command(inputs, monkeypatch):
    _, state, _, _ = inputs
    candidate = state / 'evaluations' / ('f' * 64) / 'package-one/candidate'
    candidate.mkdir(parents=True)
    process = Mock(return_value=SimpleNamespace(stdin=None, stdout=None))
    monkeypatch.setattr('evaluator.runner.subprocess.Popen', process)
    monkeypatch.setattr(DockerRunner, '_exchange', lambda *args: b'{"answer":"0"}')
    DockerRunner(image=IMAGE, uses_model=False)(candidate, 'test')
    policy = RunnerPolicy(state, IMAGE)
    policy.validate(process.call_args.args[0][1:])


def test_proxies_cannot_cancel_containers_from_another_evaluator(inputs):
    _, state, _, _ = inputs
    candidate = state / 'evaluations' / ('f' * 64) / 'package-one/candidate'
    candidate.mkdir(parents=True)
    command = runner_command(candidate)
    first, second = RunnerPolicy(state, IMAGE), RunnerPolicy(state, IMAGE)
    first_host = first.translate(command)[2]
    second_host = second.translate(command)[2]
    assert first_host != second_host
    assert first.translate(['rm', '--force', command[2]])[2] == first_host


def test_unavailable_namespaces_never_fall_back_to_a_host_evaluator(inputs, monkeypatch):
    datasets, state, metric, _ = inputs
    monkeypatch.setattr('case.deploy.isolation.shutil.which', lambda name: None)
    with pytest.raises(ValueError, match='must not fall back'):
        launch(split='public', dataset=datasets / 'public.jsonl', state=state, metric=metric,
               image=IMAGE, host='127.0.0.1', port=0, command=['false'])


def test_an_environment_flag_alone_cannot_bypass_isolation(monkeypatch):
    monkeypatch.setenv('AR12_EVALUATOR_ISOLATED', '1')
    with pytest.raises(RuntimeError, match='isolated operator launcher'):
        require_isolation()


def test_train_service_uses_the_isolated_launcher(inputs, tmp_path):
    datasets, _, metric, _ = inputs
    campaign = metric.parent
    run = campaign / '.run'
    run.mkdir()
    (run / 'runner-image.txt').write_text(IMAGE)
    (metric / 'metric.json').write_text(json.dumps({'version': 'ar12-f1-v1'}))
    command, env = serve(campaign, {'release_id': 'test', 'runner_timeout_seconds': 30},
                         run, datasets / 'train.jsonl', 'train', 'conditions', 8765)
    assert command[2] == 'case.deploy.isolation'
    assert command[command.index('--split') + 1] == 'train'
    assert command[command.index('--dataset') + 1] == str(datasets / 'train.jsonl')
    assert env['ARENA_DATASET_PATH'] == str(datasets / 'train.jsonl')


@pytest.mark.parametrize('split', ['public', 'private'])
def test_closed_services_start_only_inside_the_isolated_launcher(inputs, monkeypatch, split):
    from case.deploy import private

    datasets, state, metric, journal = inputs
    legacy = journal.with_name('legacy.sqlite3')
    legacy.symlink_to(journal.name)
    monkeypatch.delenv('AR12_EVALUATOR_ISOLATED', raising=False)
    monkeypatch.setattr('sys.argv', ['private', 'serve', '--split', split,
        '--dataset', str(datasets / f'{split}.jsonl'), '--state', str(state),
        '--metric', str(metric), '--journal', str(legacy), '--runner-image', IMAGE,
        '--release-id', 'test', '--max-solutions', '3', '--finalists', '1', '--winners', '1'])
    monkeypatch.setattr(private, 'private_settings', Mock())
    app = Mock()
    monkeypatch.setattr(private, 'create_app', app)
    isolated = Mock(return_value=0)
    monkeypatch.setattr('case.deploy.isolation.launch', isolated)
    with pytest.raises(SystemExit) as stopped:
        private.main()
    assert stopped.value.code == 0
    assert isolated.call_args.kwargs['split'] == split
    assert isolated.call_args.kwargs['dataset'] == datasets / f'{split}.jsonl'
    command = isolated.call_args.kwargs['command']
    assert command[command.index('--journal') + 1] == str(journal.resolve())
    assert str(legacy) not in command
    app.assert_not_called()
