"""The request limit applies per unfinished answer, not per campaign or model instance."""

from types import SimpleNamespace

import pytest

from case.agents.reasoning_recovery import ReasoningRecovery


def response(reason='length', content='', tools=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        finish_reason=reason, message=SimpleNamespace(content=content, tool_calls=tools))])


@pytest.mark.parametrize('content', ['', 'partial visible answer'])
def test_three_max_then_one_none_even_when_hermes_requests_early_disable(content):
    saved = []
    recovery = ReasoningRecovery(save=saved.append)
    request = {'reasoning_effort': 'none', 'max_tokens': 8192, 'seed': 17}
    for effort in ['max', 'max', 'max', 'none']:
        wire = recovery.prepare(request)
        assert wire == request | {'reasoning_effort': effort}
        recovery.observe(response(content=content))
    with pytest.raises(RuntimeError, match='3 reasoning=max requests and 1 reasoning=none'):
        recovery.prepare(request)
    assert saved == [{'max_requests': 1, 'none_requests': 0}, {'max_requests': 2, 'none_requests': 0},
                     {'max_requests': 3, 'none_requests': 0}, {'max_requests': 3, 'none_requests': 1}]
    assert request['reasoning_effort'] == 'none'


@pytest.mark.parametrize(('reason', 'content', 'tools'), [
    ('stop', 'finished', None), ('tool_calls', None, [object()]),
])
def test_completed_answer_or_tool_call_resets_allowance(reason, content, tools):
    recovery = ReasoningRecovery()
    for _ in range(4):
        recovery.prepare({})
    recovery.observe(response(reason, content, tools))
    for _ in range(8):
        assert recovery.prepare({})['reasoning_effort'] == 'max'
        recovery.observe(response(reason, content, tools))


def test_empty_stop_and_incomplete_tool_call_do_not_reset_allowance():
    recovery = ReasoningRecovery()
    recovery.prepare({})
    recovery.observe(response('stop', '  '))
    recovery.prepare({})
    recovery.observe(response('length', tools=[object()]))
    assert recovery.state['max_requests'] == 2


@pytest.mark.parametrize('state', [
    {}, {'max_requests': True, 'none_requests': 0}, {'max_requests': 4, 'none_requests': 0},
    {'max_requests': 0, 'none_requests': 1}, {'max_requests': 3, 'none_requests': 2},
])
def test_invalid_persisted_counter_is_not_silently_reset(state):
    with pytest.raises(ValueError, match='Invalid reasoning recovery checkpoint'):
        ReasoningRecovery(state)
