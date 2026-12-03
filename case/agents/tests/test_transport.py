"""Проверки передачи лимитов выхода через адаптер без обращения к модели."""

import os
import py_compile
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from case.agents.hermes_runtime import (
    PRIMARY_REQUEST_FLAG,
    gateway_request,
    install_continuation_policy,
    prepare_home,
    primary_recovery,
    trace_headers,
)
from case.agents.reasoning_recovery import ReasoningRecovery, active_recovery
from case.agents.usage import agent_label


def test_auxiliary_requests_do_not_consume_or_reset_primary_retry_budget():
    recovery = ReasoningRecovery({'max_requests': 3, 'none_requests': 0})
    token = active_recovery.set(recovery)
    try:
        assert primary_recovery({'messages': []}) is None
        request = {PRIMARY_REQUEST_FLAG: True, 'messages': []}
        assert primary_recovery(request) is recovery
        assert request == {'messages': []}
        assert recovery.prepare(request)['reasoning_effort'] == 'none'
    finally:
        active_recovery.reset(token)


@pytest.mark.parametrize(('max_requests', 'none_requests', 'expected'), [(1, 0, 1), (2, 0, 2),
                                                                      (3, 0, 3), (3, 1, 4)])
def test_hermes_continuation_ceiling_uses_current_request_chain(max_requests, none_requests, expected):
    state = SimpleNamespace(length_continue_retries=17)

    def original(st):
        st.length_continue_retries += 1
        return st.length_continue_retries

    module = SimpleNamespace(_continue_text=original)
    install_continuation_policy(module)
    recovery = ReasoningRecovery({'max_requests': max_requests, 'none_requests': none_requests})
    token = active_recovery.set(recovery)
    try:
        assert module._continue_text(state) == expected
    finally:
        active_recovery.reset(token)


def test_unmanaged_hermes_calls_keep_their_own_continuation_counter():
    state = SimpleNamespace(length_continue_retries=17)
    module = SimpleNamespace(_continue_text=lambda st: st.length_continue_retries)
    install_continuation_policy(module)
    token = active_recovery.set(ReasoningRecovery())
    try:
        assert module._continue_text(state) == 17
    finally:
        active_recovery.reset(token)


@pytest.mark.parametrize('existing_cache', [False, True])
def test_review_imports_leave_frozen_snapshot_byte_identical(tmp_path, monkeypatch, existing_cache):
    # Copied/restored sources have new timestamps; importing may regenerate even
    # an existing .pyc, which must remain part of the immutable package digest.
    candidate = tmp_path / 'candidate'
    candidate.mkdir()
    source = candidate / 'solve.py'
    source.write_text('VALUE = 42\n')
    if existing_cache:
        py_compile.compile(str(source), doraise=True)
    snapshot = tmp_path / 'review-snapshot'
    shutil.copytree(candidate, snapshot)
    copied = snapshot / 'solve.py'
    os.utime(copied, (source.stat().st_atime, source.stat().st_mtime + 10))
    before = {str(p.relative_to(snapshot)): p.read_bytes() for p in snapshot.rglob('*') if p.is_file()}
    monkeypatch.setattr(os, 'environ', dict(os.environ))
    monkeypatch.setattr(sys, 'dont_write_bytecode', False)
    prepare_home(tmp_path / 'hermes-home', 'synthetic-model')
    assert sys.dont_write_bytecode is True
    script = ('import sys; sys.path.insert(0, sys.argv[1]); import solve; '
              'assert sys.dont_write_bytecode; print(solve.VALUE)')
    result = subprocess.run([sys.executable, '-c', script, str(snapshot)],
                            capture_output=True, text=True, check=True, env=dict(os.environ))
    assert result.stdout.strip() == '42'
    assert before == {str(p.relative_to(snapshot)): p.read_bytes() for p in snapshot.rglob('*') if p.is_file()}


@pytest.mark.parametrize("name", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("extra_body", [False, True])
def test_preserves_explicit_output_budget(name, extra_body):
    """Сохраняет лимит как из аргументов SDK, так и из extra_body."""
    budget = {name: 16384}
    request = {"extra_body": budget} if extra_body else budget
    result = gateway_request(request, "campaign-model")
    assert result[name] == 16384
    assert result["model"] == "campaign-model"
    assert result["stream"] is False


@pytest.mark.parametrize("value", [None, 0, -1, True, "16384", object()])
def test_omits_unset_or_invalid_output_budget(value):
    """Не передаёт sentinel SDK и некорректные значения как лимит токенов."""
    result = gateway_request({"max_tokens": value}, "model")
    assert "max_tokens" not in result


def test_does_not_set_default_budget_or_mutate_request():
    """Не вводит новый лимит и не изменяет исходные аргументы Hermes."""
    request = {"extra_body": {"max_completion_tokens": 8192}}
    assert "max_tokens" not in gateway_request({}, "model")
    assert "max_completion_tokens" not in gateway_request({}, "model")
    gateway_request(request, "model")
    assert request == {"extra_body": {"max_completion_tokens": 8192}}


def test_sampling_is_fixed_by_campaign_not_incoming_hermes_settings():
    request = {'seed': 999, 'temperature': 1, 'extra_body': {'seed': 100, 'top_p': 0.5}}
    result = gateway_request(request, 'model', seed=123)
    assert (result['seed'], result['temperature'], result['top_p']) == (123, 0, 1)
    assert request['seed'] == 999


@pytest.mark.parametrize('override', [
    {'reasoning_effort': 'none'}, {'reasoning': {'effort': 'none'}},
    {'reasoning': {'enabled': False}}, {'thinking': {'type': 'disabled'}},
])
@pytest.mark.parametrize('extra_body', [False, True])
def test_reasoning_exhaustion_recovery_disable_is_preserved(override, extra_body):
    request = {'messages': [], 'max_tokens': 8192, **({'extra_body': override} if extra_body else override)}
    result = gateway_request(request, 'fixed', seed=123)
    assert result['reasoning_effort'] == 'none'
    assert result['max_tokens'] == 8192
    assert (result['model'], result['seed'], result['temperature'], result['top_p']) == ('fixed', 123, 0, 1)


@pytest.mark.parametrize('override', [{}, {'reasoning': {'enabled': True, 'effort': 'max'}},
                                      {'thinking': {'type': 'enabled'}}])
def test_normal_model_calls_keep_campaign_reasoning_effort(override):
    assert gateway_request(override, 'fixed')['reasoning_effort'] == 'max'


def test_trace_attribution_does_not_change_model_request_and_context_does_not_leak():
    request = {'messages': [], 'max_tokens': 8192}
    before = gateway_request(request, 'model')
    token = agent_label.set(('researcher', 'candidate-2'))
    try:
        assert trace_headers('orchestrator-123') == {
            'X-AR12-Agent-Role': 'researcher', 'X-AR12-Agent-Task': 'candidate-2',
            'X-AR12-Agent-Run': 'orchestrator-123',
        }
        assert gateway_request(request, 'model') == before
    finally:
        agent_label.reset(token)
    assert trace_headers() == {'X-AR12-Agent-Role': 'unattributed'}


def test_invalid_trace_labels_cannot_break_http_headers():
    token = agent_label.set(('reviewer', 'task\r\nAuthorization: bogus'))
    try:
        assert trace_headers('не-ascii') == {'X-AR12-Agent-Role': 'reviewer'}
    finally:
        agent_label.reset(token)
