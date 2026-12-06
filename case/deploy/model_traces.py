"""Durable operator-only model requests/responses, captured before agent processing."""

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from uuid import uuid4


def write_bytes(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix='.trace-', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path, value):
    write_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def attribution(context):
    context = context or {}
    role = context.get('role')
    result = {'role': role if role in {'orchestrator', 'researcher', 'reviewer'} else 'unattributed'}
    for key in ('task', 'run_id'):
        value = context.get(key)
        result[key] = value if isinstance(value, str) and re.fullmatch(r'[\w.-]{1,128}', value) else None
    return result


class TraceStore:
    def __init__(self, directory: Path, identity: dict):
        directory = directory.absolute()
        if directory.resolve() != directory:
            raise ValueError('Model traces cannot follow host symlinks')
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        if directory.stat().st_mode & 0o077:
            raise ValueError('Model traces must be accessible only to their owner')
        self.directory = directory / uuid4().hex
        self.directory.mkdir(mode=0o700)
        self.identity = identity
        write_json(self.directory / 'session.json', {
            'schema_version': 1, 'created_at': datetime.now(UTC).isoformat(), **identity,
        })

    def start(self, body, context=None):
        return TraceRequest(self, body, context)


class TraceRequest:
    def __init__(self, store, body, context):
        self.started = monotonic()
        self.directory = store.directory / uuid4().hex
        self.directory.mkdir(mode=0o700)
        request = json.loads(body)
        self.record = {
            'schema_version': 1, 'request_id': self.directory.name,
            'state': 'pending', 'started_at': datetime.now(UTC).isoformat(),
            **store.identity, **attribution(context),
            'model': request.get('model'),
            'parameters': {key: request.get(key) for key in (
                'max_tokens', 'max_completion_tokens', 'reasoning_effort', 'seed', 'temperature', 'top_p',
            )},
        }
        # Persist before contacting the upstream: a killed process leaves a visible pending attempt.
        write_bytes(self.directory / 'request.json', body)
        write_json(self.directory / 'record.json', self.record)

    def finish(self, status, body):
        # Preserve the exact HTTP response body, including non-JSON errors, before parsing/redaction.
        write_bytes(self.directory / 'response.body', body)
        try:
            response = json.loads(body)
        except (ValueError, UnicodeError):
            response = None
        valid = isinstance(response, dict)
        state = ('http_error' if not 200 <= status < 300 else
                 'response_received' if valid else 'invalid_response')
        self.record.update(state=state, http_status=status, seconds=monotonic() - self.started,
                           finished_at=datetime.now(UTC).isoformat())
        if valid:
            self.record.update(generation_id=response.get('id'), usage=response.get('usage'),
                               response_model=response.get('model'),
                               system_fingerprint=response.get('system_fingerprint'),
                               finish_reasons=[choice.get('finish_reason') for choice in response.get('choices', [])
                                               if isinstance(choice, dict)]
                               if isinstance(response.get('choices', []), list) else [])
        write_json(self.directory / 'record.json', self.record)

    def failed(self, error):
        # Transport exceptions can contain credential-bearing URLs/headers; retain the type only.
        self.record.update(state='transport_error', error_type=type(error).__name__,
                           seconds=monotonic() - self.started, finished_at=datetime.now(UTC).isoformat())
        write_json(self.directory / 'record.json', self.record)
