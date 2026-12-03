"""Hermes transport adapter for the AR-12 model gateway."""

import json
import os
import re
import sys
import threading
from functools import wraps
from pathlib import Path
from time import monotonic
from typing import Any

from case.agents.reasoning_recovery import ReasoningRecovery, active_recovery
from case.agents.usage import ROLE_HEADER, agent_label

CONFIG_BASE_URL = "http://arena-gateway.invalid/v1"
REQUEST_TIMEOUT = 131460
RUNNER_TIMEOUT = 604800
PRIMARY_REQUEST_FLAG = '_ar12_primary_request'


def primary_recovery(request):
    """Consume local provenance; compression/other auxiliary requests have no primary marker."""
    return active_recovery.get() if request.pop(PRIMARY_REQUEST_FLAG, False) else None


def install_continuation_policy(module):
    """Align Hermes' text ceiling with the durable consecutive-request allowance."""
    original = getattr(module, '_continue_text', None)
    if not callable(original):
        raise TypeError('Unsupported Hermes text continuation runtime')

    @wraps(original)
    def continue_text(state, *args, **kwargs):
        recovery = active_recovery.get()
        if recovery is not None and any(recovery.state.values()):
            # Hermes keeps this counter after successful tool calls. The SDK
            # policy resets then, so the two ceilings must use the same chain.
            state.length_continue_retries = max(0, sum(recovery.state.values()) - 1)
        return original(state, *args, **kwargs)

    module._continue_text = continue_text


def gateway_message(message: dict[str, Any]) -> dict[str, Any]:
    """Оставляет поля сообщения, которые понимает модельный gateway."""
    result = {key: message[key] for key in (
        "role", "content", "tool_calls", "tool_call_id", "reasoning_content"
    ) if key in message}
    if isinstance(result.get("tool_calls"), list):
        result["tool_calls"] = [{
            "id": call["id"],
            "type": call["type"],
            "function": {key: call["function"][key] for key in ("name", "arguments")},
        } for call in result["tool_calls"]]
    return result


def gateway_request(request: dict[str, Any], model: str, seed: int = 42) -> dict[str, Any]:
    """Нормализует запрос Hermes и закрепляет выбранную для кампании модель."""
    extra = request.get("extra_body")
    if isinstance(extra, dict):
        request = request | extra
    result = {
        key: request[key]
        for key in ("messages", "tools", "tool_choice")
        if key in request
    }
    if "messages" in result:
        result["messages"] = [gateway_message(message) for message in result["messages"]]
    # Передаём явный бюджет Hermes; отсутствие лимита не заменяем своим значением.
    for key in ("max_tokens", "max_completion_tokens"):
        value = request.get(key)
        if type(value) is int and value > 0:
            result[key] = value
    reasoning = request.get('reasoning')
    thinking = request.get('thinking')
    disable_reasoning = (
        request.get('reasoning_effort') == 'none'
        or isinstance(reasoning, dict) and (reasoning.get('enabled') is False or reasoning.get('effort') == 'none')
        or isinstance(thinking, dict) and thinking.get('type') == 'disabled'
    )
    # Preserve explicit wire settings here. The conversation-scoped recovery
    # policy below delays Hermes' early disable until three max requests failed.
    result.update(model=model, stream=False, reasoning_effort='none' if disable_reasoning else 'max',
                  seed=seed, temperature=0, top_p=1)
    return result


def trace_headers(run_id=None):
    """Attach attribution to the local operator proxy; it never forwards these headers upstream."""
    role, task = agent_label.get()
    headers = {'X-AR12-Agent-Role': role if role in {'orchestrator', 'researcher', 'reviewer'} else 'unattributed'}
    for name, value in (('X-AR12-Agent-Task', task), ('X-AR12-Agent-Run', run_id)):
        if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', value):
            headers[name] = value
    return headers


class ModelState:
    def __init__(self) -> None:
        """Создаёт потокобезопасный флаг ошибки для остановки всех модельных вызовов."""
        self.failed = threading.Event()

    def check(self) -> None:
        """Блокирует дальнейшие запросы после ошибки модельного gateway."""
        if self.failed.is_set():
            raise RuntimeError("model gateway failed; further requests disabled")


def prepare_home(home: Path, model: str) -> None:
    """Создаёт конфигурацию Hermes для заданной модели и длительных задач."""
    home.mkdir(parents=True, exist_ok=True)
    # Imports during inspection must not rewrite a frozen candidate's .pyc files.
    sys.dont_write_bytecode = True
    (home / "config.yaml").write_text(
        Path(__file__).with_name("hermes.yaml").read_text(encoding="utf-8").replace(
            "__CAMPAIGN_MODEL__", json.dumps(model)
        ), encoding="utf-8"
    )
    os.environ.update({
        "HERMES_HOME": str(home),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HERMES_SINGLE_QUERY_SESSION": "1",
        "OPENAI_BASE_URL": CONFIG_BASE_URL,
        "OPENAI_API_KEY": "arena-runtime-injects-credentials",
        "OPENAI_MODEL": model,
        "HERMES_API_TIMEOUT": str(REQUEST_TIMEOUT),
        "HERMES_API_CALL_STALE_TIMEOUT": str(REQUEST_TIMEOUT),
        "TERMINAL_TIMEOUT": str(RUNNER_TIMEOUT),
        "TERMINAL_MAX_FOREGROUND_TIMEOUT": str(RUNNER_TIMEOUT),
        "TERMINAL_LIFETIME_SECONDS": str(RUNNER_TIMEOUT),
    })


def install(base_url: str, model: str, timeout: float, api_key: str = "arena", *, usage_log=None,
            seed: int = 42, trace_run_id: str | None = None) -> ModelState:
    """Подключает транспорт Hermes к заданному gateway и включает учёт вызовов."""
    import httpx
    import openai  # pyright: ignore[reportMissingImports]  # Provided by the pinned Hermes image.
    from openai.resources.chat.completions import AsyncCompletions, Completions  # pyright: ignore[reportMissingImports]

    state = ModelState()
    original_init = openai.OpenAI.__init__
    original_async_init = openai.AsyncOpenAI.__init__
    original_create = Completions.create
    original_async_create = AsyncCompletions.create

    @wraps(original_init)
    def initialize(self, *args, **kwargs):
        """Настраивает синхронный SDK-клиент на заданный маршрут без скрытых повторов."""
        kwargs.update(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
        kwargs["http_client"] = httpx.Client(trust_env=False, timeout=timeout)
        original_init(self, *args, **kwargs)

    @wraps(original_async_init)
    def initialize_async(self, *args, **kwargs):
        """Настраивает асинхронный SDK-клиент с теми же параметрами маршрута."""
        kwargs.update(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
        kwargs["http_client"] = httpx.AsyncClient(trust_env=False, timeout=timeout)
        original_async_init(self, *args, **kwargs)

    @wraps(original_create)
    def create(self, *args, **kwargs):
        """Отправляет синхронный запрос и записывает полученный расход или отсутствие учёта."""
        state.check()
        recovery = primary_recovery(kwargs)
        request = gateway_request(kwargs, model, seed)
        if recovery is not None:
            request = recovery.prepare(request)
        started = monotonic()
        response = None
        try:
            response = original_create(self, *args, **request,
                                       extra_headers=trace_headers(trace_run_id))
            if recovery is not None:
                recovery.observe(response)
            return response
        except Exception:  # noqa: BLE001 -- all transport failures must halt further model calls.
            state.failed.set()
            raise RuntimeError("model gateway request failed") from None
        finally:
            if usage_log is not None:
                usage_log.write("model", started, response, seed=seed)

    @wraps(original_async_create)
    async def create_async(self, *args, **kwargs):
        """Отправляет асинхронный запрос и учитывает его в журнале текущей роли."""
        state.check()
        recovery = primary_recovery(kwargs)
        request = gateway_request(kwargs, model, seed)
        if recovery is not None:
            request = recovery.prepare(request)
        started = monotonic()
        response = None
        try:
            response = await original_async_create(self, *args, **request,
                                                   extra_headers=trace_headers(trace_run_id))
            if recovery is not None:
                recovery.observe(response)
            return response
        except Exception:  # noqa: BLE001 -- same failure boundary for the asynchronous client.
            state.failed.set()
            raise RuntimeError("model gateway request failed") from None
        finally:
            if usage_log is not None:
                usage_log.write("model", started, response, seed=seed)

    # Оба клиента SDK используют один маршрут, включая вызовы делегированных задач.
    openai.OpenAI.__init__ = initialize
    openai.AsyncOpenAI.__init__ = initialize_async
    Completions.create = create
    AsyncCompletions.create = create_async

    import tools.async_delegation as async_delegate  # pyright: ignore[reportMissingImports]
    import tools.delegate_tool as delegate  # pyright: ignore[reportMissingImports]
    from agent import turn_truncation  # pyright: ignore[reportMissingImports]
    from run_agent import AIAgent  # pyright: ignore[reportMissingImports]

    install_continuation_policy(turn_truncation)
    original_build = AIAgent._build_api_kwargs

    @wraps(original_build)
    def build_primary(self, *args, **kwargs):
        request = original_build(self, *args, **kwargs)
        # SDK strips this local marker before the gateway. Auxiliary clients
        # bypass AIAgent's builder and must not consume/reset the retry budget.
        if self.api_mode == 'chat_completions':
            request = request | {PRIMARY_REQUEST_FLAG: True}
        return request

    AIAgent._build_api_kwargs = build_primary
    original_run = AIAgent.run_conversation

    @wraps(original_run)
    def track_turn(self, *args, **kwargs):
        """Scope attribution and retry allowance to this agent, including nested delegates."""
        prompt = args[0] if args else kwargs.get("user_input", "")
        label = getattr(self, "_ar12_usage_label", None)
        if label is None:
            match = ROLE_HEADER.match(prompt) if isinstance(prompt, str) else None
            label = (match[1], match[2]) if match else ("unattributed", None)
            self._ar12_usage_label = label
        token = agent_label.set(label)
        recovery_token = active_recovery.set(getattr(self, '_ar12_reasoning_recovery', None) or ReasoningRecovery())
        started = monotonic()
        try:
            return original_run(self, *args, **kwargs)
        finally:
            try:
                if usage_log is not None:
                    usage_log.write("turn", started)
            finally:
                active_recovery.reset(recovery_token)
                agent_label.reset(token)

    AIAgent.run_conversation = track_turn

    async_delegate._STALE_IDLE_SECONDS = RUNNER_TIMEOUT
    async_delegate._STALE_IN_TOOL_SECONDS = RUNNER_TIMEOUT
    delegate._HEARTBEAT_STALE_CYCLES_IDLE = RUNNER_TIMEOUT // 30
    delegate._HEARTBEAT_STALE_CYCLES_IN_TOOL = RUNNER_TIMEOUT // 30
    AIAgent._try_recover_primary_transport = lambda *args, **kwargs: False
    AIAgent._dump_api_request_debug = lambda *args, **kwargs: None
    return state


def credentials(path: Path) -> dict[str, Any]:
    """Загружает файл доступа и проверяет наличие адреса модельного API."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("model_base_url"), str):
        raise TypeError("invalid credentials")
    return data
