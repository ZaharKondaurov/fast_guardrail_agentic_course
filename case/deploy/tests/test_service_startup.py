"""Wait through the relay's startup window without hiding a dead evaluator."""

from http.client import RemoteDisconnected
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import URLError

import pytest

from case.deploy import arena


@pytest.mark.parametrize('error', [RemoteDisconnected('no response'), ConnectionResetError(),
                                 TimeoutError(), URLError('not listening')])
def test_relay_connection_failure_is_retried_until_the_evaluator_is_ready(monkeypatch, error):
    request = Mock(side_effect=[error, BytesIO(b'{"status":"ok"}')])
    monkeypatch.setattr(arena, 'urlopen', request)
    sleep = Mock()
    monkeypatch.setattr(arena.time, 'sleep', sleep)
    arena.wait_for_service('http://127.0.0.1:8765', SimpleNamespace(poll=lambda: None))
    assert request.call_count == 2
    sleep.assert_called_once_with(0.25)


def test_an_exited_evaluator_is_reported_without_retries(monkeypatch):
    request = Mock()
    monkeypatch.setattr(arena, 'urlopen', request)
    with pytest.raises(RuntimeError, match='exited before startup'):
        arena.wait_for_service('http://127.0.0.1:8765', SimpleNamespace(poll=lambda: 1))
    request.assert_not_called()


def test_startup_retries_have_a_deadline(monkeypatch):
    monkeypatch.setattr(arena.time, 'monotonic', Mock(side_effect=[0, 1, 16]))
    monkeypatch.setattr(arena.time, 'sleep', Mock())
    request = Mock(side_effect=RemoteDisconnected('not ready'))
    monkeypatch.setattr(arena, 'urlopen', request)
    with pytest.raises(TimeoutError, match='did not start'):
        arena.wait_for_service('http://127.0.0.1:8765', SimpleNamespace(poll=lambda: None))
    assert request.call_count == 1
