"""Raw length responses survive continuation; traces stay outside agent-visible artifacts."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from case.deploy.agent_access import Route
from case.deploy.model_traces import TraceStore


@pytest.fixture
def traced(tmp_path):
    store = TraceStore(tmp_path / 'model-traces', {'campaign': 'synthetic', 'release_id': 'release'})
    route = Route('model', 'https://upstream.invalid/v1', 'AUTHORIZATION_SECRET',
                  {'research_model': 'fixed', 'seed': 123}, traces=store)
    return store, route


def records(store):
    return [json.loads(path.read_text()) for path in store.directory.glob('*/record.json')]


def request(**kwargs):
    return json.dumps({'model': 'fixed', 'messages': [{'role': 'user', 'content': 'test'}], **kwargs}).encode()


def test_raw_length_response_is_durable_before_continuation_and_includes_token_details(traced):
    store, route = traced
    raw = json.dumps({'id': 'generation-length', 'model': 'fixed', 'choices': [
        {'index': 0, 'finish_reason': 'length', 'message': {'role': 'assistant', 'content': '',
         'reasoning': 'Stop.' * 1000, 'reasoning_details': [{'type': 'reasoning.text', 'text': 'raw reasoning'}],
         'tool_calls': [{'function': {'name': 'test', 'arguments': '{incomplete'}}]}}
    ], 'usage': {'prompt_tokens': 300, 'completion_tokens': 64, 'total_tokens': 364,
                'completion_tokens_details': {'reasoning_tokens': 64}}}, ensure_ascii=False).encode()

    def transport(method, url, headers, body, timeout):
        assert records(store)[0]['state'] == 'pending'
        assert json.loads(next(store.directory.glob('*/request.json')).read_bytes()) == json.loads(body)
        assert headers == {'Authorization': 'Bearer AUTHORIZATION_SECRET', 'Content-Type': 'application/json'}
        assert json.loads(body)['max_tokens'] == 64
        assert json.loads(body)['seed'] == 123
        return 200, raw

    status, result = route.forward('POST', '/v1/chat/completions',
        request(max_tokens=64, reasoning_effort='max'), transport,
        trace_context={'role': 'reviewer', 'task': 'boosting', 'run_id': 'orchestrator-123'})
    assert status == 200 and result == json.loads(raw)
    assert next(store.directory.glob('*/response.body')).read_bytes() == raw
    row = records(store)[0]
    assert row['finish_reasons'] == ['length'] and row['state'] == 'response_received'
    assert row['usage']['completion_tokens_details']['reasoning_tokens'] == 64
    assert row['parameters']['max_tokens'] == 64
    assert row['parameters']['max_completion_tokens'] is None
    assert (row['role'], row['task'], row['run_id']) == ('reviewer', 'boosting', 'orchestrator-123')
    route.forward('POST', '/v1/chat/completions', request(), lambda *args: (200,
        b'{"id":"generation-stop","choices":[{"finish_reason":"stop","message":{"content":"done"}}]}'))
    assert {tuple(row['finish_reasons']) for row in records(store)} == {('length',), ('stop',)}
    # No normalization, continuation stitching, credential headers or request cap injection.
    assert raw in [p.read_bytes() for p in store.directory.glob('*/response.body')]
    assert all('AUTHORIZATION_SECRET' not in p.read_text() for p in store.directory.rglob('*') if p.is_file())
    assert all(p.stat().st_mode & 0o077 == 0 for p in store.directory.rglob('*'))


@pytest.mark.parametrize('status,raw,state', [
    (429, b'{"error":{"message":"provider rate limit","code":429}}', 'http_error'),
    (502, b'<html>upstream unavailable</html>', 'http_error'),
    (200, b'incomplete JSON {', 'invalid_response'),
    (200, b'[]', 'invalid_response'),
])
def test_raw_errors_are_kept_before_agent_api_redaction(traced, status, raw, state):
    store, route = traced
    if status == 200:
        with pytest.raises((ValueError, TypeError)):
            route.forward('POST', '/v1/chat/completions', request(), lambda *args: (status, raw))
    else:
        assert route.forward('POST', '/v1/chat/completions', request(), lambda *args: (status, raw)) == (
            status, {'detail': 'upstream_request_failed'})
    assert next(store.directory.glob('*/response.body')).read_bytes() == raw
    assert records(store)[0]['state'] == state and records(store)[0]['http_status'] == status


def test_transport_failure_preserves_request_without_logging_secret_exception_text(traced):
    store, route = traced

    def failed(*args):
        raise TimeoutError('AUTHORIZATION_SECRET inside unsafe error text')

    with pytest.raises(TimeoutError):
        route.forward('POST', '/v1/chat/completions', request(), failed)
    row = records(store)[0]
    assert row['state'] == 'transport_error' and row['error_type'] == 'TimeoutError'
    assert not list(store.directory.glob('*/response.body'))
    assert all('AUTHORIZATION_SECRET' not in p.read_text() for p in store.directory.rglob('*') if p.is_file())


def test_pending_attempt_and_parallel_requests_do_not_overwrite_each_other(traced):
    store, route = traced
    pending = store.start(request())
    assert json.loads((pending.directory / 'record.json').read_text())['state'] == 'pending'
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: route.forward('POST', '/v1/chat/completions', request(max_tokens=i + 1),
                      lambda *args: (200, b'{"choices":[]}')), range(12)))
    assert len(records(store)) == 13
    assert sum(row['state'] == 'pending' for row in records(store)) == 1
    assert len(list(store.directory.glob('*/request.json'))) == 13
    assert len(list(store.directory.glob('*/response.body'))) == 12


def test_traces_are_not_created_for_policy_rejections_or_fake_models_listing(traced):
    store, route = traced
    with pytest.raises(ValueError):
        route.forward('POST', '/v1/chat/completions', b'{"model":"foreign","messages":[]}')
    assert route.forward('GET', '/v1/models', b'')[0] == 200
    assert records(store) == []


def test_trace_directory_rejects_symlinks_and_shared_permissions(tmp_path):
    target = tmp_path / 'target'
    target.mkdir(mode=0o700)
    link = tmp_path / 'link'
    link.symlink_to(target)
    with pytest.raises(ValueError, match='symlink'):
        TraceStore(link, {})
    target.chmod(0o755)
    with pytest.raises(ValueError, match='owner'):
        TraceStore(target, {})
