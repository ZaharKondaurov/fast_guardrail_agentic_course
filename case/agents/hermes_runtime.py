"""Hermes transport adapter for the AR-12 model gateway."""

import json
import os
import threading
from functools import wraps
from pathlib import Path
from time import monotonic
from typing import Any

from case.agents.usage import ROLE_HEADER, agent_label

CONFIG_BASE_URL = "http://arena-gateway.invalid/v1"
REQUEST_TIMEOUT = 131460
RUNNER_TIMEOUT = 604800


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
    result.update(model=model, stream=False, reasoning_effort="max", seed=seed, temperature=0, top_p=1)
    return result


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
    (home / "config.yaml").write_text(
        Path(__file__).with_name("hermes.yaml").read_text(encoding="utf-8").replace(
            "__CAMPAIGN_MODEL__", json.dumps(model)
        ), encoding="utf-8"
    )
    os.environ.update({
        "HERMES_HOME": str(home),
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
            seed: int = 42) -> ModelState:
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
        started = monotonic()
        response = None
        try:
            response = original_create(self, *args, **gateway_request(kwargs, model, seed))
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
        started = monotonic()
        response = None
        try:
            response = await original_async_create(self, *args, **gateway_request(kwargs, model, seed))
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
    from run_agent import AIAgent  # pyright: ignore[reportMissingImports]

    if usage_log is not None:
        original_run = AIAgent.run_conversation

        @wraps(original_run)
        def track_turn(self, *args, **kwargs):
            """Устанавливает роль и задачу на время хода для атрибуции вложенных запросов."""
            prompt = args[0] if args else kwargs.get("user_input", "")
            label = getattr(self, "_ar12_usage_label", None)
            if label is None:
                match = ROLE_HEADER.match(prompt) if isinstance(prompt, str) else None
                label = (match[1], match[2]) if match else ("unattributed", None)
                self._ar12_usage_label = label
            # Метка действует только в контексте текущего хода и сбрасывается при выходе.
            token = agent_label.set(label)
            started = monotonic()
            try:
                return original_run(self, *args, **kwargs)
            finally:
                try:
                    usage_log.write("turn", started)
                finally:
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
