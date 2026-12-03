"""Operator-owned, endpoint-bound API gateways; no upstream secrets enter agent containers."""

import json
import math
import re
import shutil
import socketserver
import threading
import urllib.error
import urllib.parse
import urllib.request
from contextlib import ExitStack
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

if __package__:
    from .model_traces import TraceStore
    from .upload_limits import MAX_BODY_BYTES
else:
    from model_traces import TraceStore
    from upload_limits import MAX_BODY_BYTES

MAX_BODY = MAX_BODY_BYTES
PORTS = {'model': 18760, 'train': 18765, 'public': 18767, 'private': 18766}
READINESS = {'mode', 'gate_enabled', 'journal_ready', 'max_solutions', 'finalists',
             'output_count', 'evaluation_enabled', 'release_id'}


def source_view(source, destination):
    """Expose framework and training source, without old models, run artifacts or linked files."""
    ignored = {'.git', '.run', '.results', '.venv', '__pycache__', '.pytest_cache', '.ruff_cache'}
    for path in source.rglob('*'):
        relative = path.relative_to(source)
        if ignored & set(relative.parts):
            continue
        if (path.is_symlink() or path.name.startswith('.env')
                or path.name in {'public.jsonl', 'private.jsonl'}
                or path.name.endswith(('.public.jsonl', '.private.jsonl'))):
            raise ValueError('Operator secrets and closed data are not framework source')
        if path.is_file() and path.suffix in {'.py', '.yaml', '.md'}:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch(method, url, headers, body, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    request = urllib.request.Request(url, data=body if method == 'POST' else None,
                                     headers=headers, method=method)
    try:
        response = opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        data = response.read(MAX_BODY + 1)
        if len(data) > MAX_BODY:
            raise ValueError('Upstream response exceeds the allowed size')
        return response.status, data


@dataclass
class Route:
    kind: str
    upstream: str
    credential: str
    config: dict
    timeout: float = 3600
    traces: TraceStore | None = None

    def __post_init__(self):
        url = urllib.parse.urlsplit(self.upstream)
        if (url.scheme not in {'http', 'https'} or not url.hostname or url.username or url.password
                or url.query or url.fragment):
            raise ValueError('An API route must have one fixed HTTP(S) upstream')

    def forward(self, method, path, body, transport=fetch, *, trace_context=None):
        if self.kind == 'model':
            if method == 'GET' and path == '/v1/models':
                return 200, {'object': 'list', 'data': [{'id': self.config['research_model'],
                    'object': 'model', 'created': 0, 'owned_by': 'configured'}]}
            if method != 'POST' or path != '/v1/chat/completions':
                raise ValueError('Only configured model completions are permitted')
            payload = json.loads(body)
            allowed = {'model', 'messages', 'tools', 'tool_choice', 'stream', 'reasoning_effort',
                       'max_tokens', 'max_completion_tokens', 'seed', 'temperature', 'top_p'}
            if (not isinstance(payload, dict) or set(payload) - allowed
                    or payload.get('model') != self.config['research_model']
                    or payload.get('stream', False) is not False):
                raise ValueError('Model override, streaming or extra API routes are forbidden')
            if 'tools' in payload and (not isinstance(payload['tools'], list)
                    or any(not isinstance(tool, dict) or tool.get('type') != 'function'
                           for tool in payload['tools'])):
                raise ValueError('Only local function tools are allowed')
            if not isinstance(payload.get('messages'), list):
                raise ValueError('Expected chat messages')
            for message in payload['messages']:
                content = message.get('content')
                if isinstance(content, list):
                    for block in content:
                        if (block.get('type') != 'text' and not (
                                block.get('type') == 'image_url'
                                and block.get('image_url', {}).get('url', '').startswith('data:'))):
                            raise ValueError('External media and remote data fetches are forbidden')
            suffix = '/chat/completions'
            # The host owns sampling settings, including requests sent outside the SDK adapter.
            body = json.dumps({**payload, 'seed': self.config.get('seed', 42),
                               'temperature': 0, 'top_p': 1}, ensure_ascii=False).encode()
        else:
            valid = ((method == 'GET' and path in {'/healthz', '/v1/search-readiness'})
                     or (method == 'POST' and path == '/v1/evaluations')
                     or (method == 'GET' and path == '/v1/evaluations')
                     or (self.kind != 'private' and method == 'GET'
                         and re.fullmatch(r'/v1/evaluations/[0-9a-f]{64}', path)))
            if not valid:
                raise ValueError('No arbitrary URLs, files, other campaigns or API endpoints')
            suffix = path
        trace = self.traces.start(body, trace_context) if self.kind == 'model' and self.traces is not None else None
        try:
            status, raw = transport(method, self.upstream.rstrip('/') + suffix,
                {'Authorization': 'Bearer ' + self.credential, 'Content-Type': 'application/json'},
                body, self.timeout)
        except BaseException as error:
            if trace is not None:
                trace.failed(error)
            raise
        if trace is not None:
            trace.finish(status, raw)
        if not 200 <= status < 300:
            try:
                missing = json.loads(raw) == {'detail': {'code': 'no_evaluation'}}
            except ValueError:
                missing = False
            return status, ({'detail': {'code': 'no_evaluation'}} if missing
                            else {'detail': 'upstream_request_failed'})
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise TypeError('Unexpected API response')
        if path == '/healthz':
            if payload != {'status': 'ok'}:
                raise ValueError('Health endpoints must not expose data')
            return status, payload
        if self.kind == 'model':
            return status, payload
        if path == '/v1/search-readiness':
            if set(payload) != READINESS or payload['release_id'] != self.config['release_id']:
                raise ValueError('Evaluator belongs to a different campaign')
        elif self.kind == 'private':
            if set(payload) != {'status'} or payload['status'] not in {'running', 'complete', 'failed'}:
                raise ValueError('Private may return status only')
        elif self.kind == 'public':
            keys = {'status', 'evaluation_id'} | ({'scores'} if payload.get('status') == 'complete' else set())
            if (set(payload) != keys or payload['status'] not in {'running', 'complete', 'failed'}
                    or not re.fullmatch(r'[0-9a-f]{64}', payload['evaluation_id'])
                    or not isinstance(payload.get('scores', []), list)
                    or any(set(row) != {'candidate_id', 'score'}
                           or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', row['candidate_id'])
                           or type(row['score']) not in (int, float) or not math.isfinite(row['score'])
                           for row in payload.get('scores', []))):
                raise ValueError('Public may return aggregate scores only')
        elif 'params' in payload:
            params = payload['params']
            if (payload.get('split') != 'train' or params.get('dataset_id') != self.config['dataset_id']
                    or params.get('conditions_id') != self.config['conditions_id']):
                raise ValueError('Train response belongs to a different campaign')
        elif set(payload) != {'evaluation_id', 'status'}:
            raise ValueError('Unexpected train API response')
        return status, payload


class Gateway(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path, route):
        self.route = route
        super().__init__(str(path), GatewayRequest)
        path.chmod(0o600)


class GatewayRequest(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def handle_request(self):
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if size < 0 or size > MAX_BODY or self.headers.get('Transfer-Encoding'):
                if size > MAX_BODY:
                    self.send_error(413, 'Request body too large')
                    return
                raise ValueError('Invalid request size')
            body = self.rfile.read(size)
            status, payload = cast(Gateway, self.server).route.forward(self.command, self.path, body,
                trace_context={key: self.headers.get(header) for key, header in (
                    ('role', 'X-AR12-Agent-Role'), ('task', 'X-AR12-Agent-Task'), ('run_id', 'X-AR12-Agent-Run'),
                )})
        except Exception:  # noqa: BLE001 -- never return operator secrets or upstream errors.
            status, payload = 502, {'detail': 'request_outside_campaign_scope_or_unavailable'}
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_POST = do_GET = handle_request


class OperatorAccess:
    def __init__(self, args, *, start=True):
        self.args, self.start = args, start
        self.stack = ExitStack()

    def __enter__(self):
        try:
            args = self.args
            self.directory = Path(self.stack.enter_context(TemporaryDirectory(prefix='ar12-agent-access-')))
            root = Path(__file__).resolve().parents[2]
            source_view(root / 'case/agents', self.directory / 'source/agents')
            source_view(root / 'case/ways/baseline', self.directory / 'source/baseline')
            config = json.loads((args.workspace / 'campaign/runtime.json').read_text())
            access = json.loads(args.credentials.read_text())
            if access['model'] != config['research_model']:
                raise ValueError('Model access differs from the staged campaign')
            self.traces = None
            if self.start:
                origin = json.loads((args.workspace / '.agent-origin.json').read_text())
                campaign = Path(origin['campaign']).resolve(strict=True)
                traces = campaign / '.run/model-traces'
                if traces.is_relative_to(args.workspace.resolve()) or origin['runtime'] != config:
                    raise ValueError('Model traces must stay outside the matching agent workspace')
                self.traces = TraceStore(traces, {'campaign': str(campaign), **{key: config.get(key) for key in
                    ('release_id', 'conditions_id', 'dataset_id')}})
            routes = {'model': Route('model', access['model_base_url'], access.get('api_key', 'arena'),
                                     config, float(access.get('model_request_timeout', 131460)), self.traces)}
            for name in ('train', 'public'):
                url = getattr(args, f'{name}_url')
                token = getattr(args, f'{name}_token')
                if bool(url) != bool(token):
                    raise ValueError(f'Set the {name} URL and token together')
                if url:
                    routes[name] = Route(name, url, token.read_text().strip(), config)
            self.private = None
            if args.private_config:
                if args.config is None:
                    raise ValueError('Private access requires the campaign configuration')
                self.private = json.loads(args.config.read_text())
                if args.private_token is None:
                    raise ValueError('Private access requires its own submit token')
                routes['private'] = Route('private', self.private['url'],
                    args.private_token.read_text().strip(), config)
            elif args.private_token is not None:
                raise ValueError('Do not expose private access without campaign configuration')
            self.urls = {name: f'http://127.0.0.1:{PORTS[name]}' for name in routes}
            safe = {key: access[key] for key in ('model', 'model_timeout', 'model_request_timeout') if key in access}
            safe.update(model_base_url=self.urls['model'] + '/v1', api_key='local-campaign-proxy')
            (self.directory / 'model-access.json').write_text(json.dumps(safe))
            manifest = []
            for name, route in routes.items():
                manifest.append({'port': PORTS[name], 'socket': name + '.sock'})
                if name != 'model':
                    (self.directory / f'{name}-token').write_text('local-campaign-proxy\n')
                if self.start:
                    server = self.stack.enter_context(Gateway(self.directory / (name + '.sock'), route))
                    threading.Thread(target=server.serve_forever, daemon=True).start()
                    self.stack.callback(server.shutdown)
            (self.directory / 'routes.json').write_text(json.dumps(manifest))
            if self.private:
                (self.directory / 'campaign.json').write_text(json.dumps({
                    'url': self.urls['private'], 'token_file': '/run/arena/private-token',
                    'finalists': self.private['finalists'], 'output_count': self.private['output_count'],
                }))
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *args):
        return self.stack.__exit__(*args)
