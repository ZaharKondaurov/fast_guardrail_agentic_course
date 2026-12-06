#!/usr/bin/env bash
# Start the skill-enabled Hermes chat and persist its traces on the host.
set -euo pipefail

skill_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
project_dir=$(cd -- "$skill_dir/.." && pwd -P)
session_name="chat-$(date +%Y%m%d-%H%M%S)-${RANDOM}"
traces_root="$project_dir/.run/skill-chat"
env_file="$project_dir/.env"
image="ar12-hermes:configured"
use_tty=true
chat_args=()

usage() {
  cat <<'HELP'
Запуск Hermes с навыком ar12-guardrail и сохранением трейсов на хосте.

  bash skill/scripts/run_chat.sh [параметры]

Параметры запуска:
  --name, -n NAME       Имя папки сеанса (по умолчанию: дата, время и случайный суффикс)
  --traces-root DIR     Родительский каталог трейсов (по умолчанию: .run/skill-chat в проекте)
  --env-file FILE       Docker env-file (по умолчанию: .env в проекте)
  --image IMAGE         Образ с Hermes (по умолчанию: ar12-hermes:configured)
  --no-tty             Не выделять TTY; stdin всё равно передаётся в контейнер
  --help, -h           Показать справку

Параметры агента:
  --verbose, -v        Показать наблюдаемые вызовы навыка
  --prompt TEXT        Один запрос; значение - читает stdin целиком
  --model MODEL        Модель LLM
  --base-url URL       Адрес API
  --api-key-env NAME   Имя переменной с API-ключом внутри контейнера
  --max-tokens N       Лимит токенов ответа
  --max-iterations N   Лимит итераций агента
  --without-skill      Контрольный запуск без подключённого навыка
  --no-web             Не подключать инструменты веб-поиска и чтения страниц
  --solver-python BIN  CPython 3.12 внутри выбранного образа

Трейсы: <traces-root>/<name>/session/{run.json,turn-0001.json,...}.
Имя должно быть новым. При интерактивном запуске /exit завершает сеанс.
HELP
}

fail() {
  printf 'run_chat: %s\n' "$*" >&2
  exit 2
}

while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --name|-n|--traces-root|--env-file|--image)
      (($# >= 2)) && [[ -n "$2" ]] || fail "Укажите значение для $1."
      case "$1" in
        --name|-n) session_name=$2 ;;
        --traces-root) traces_root=$2 ;;
        --env-file) env_file=$2 ;;
        --image) image=$2 ;;
      esac
      shift 2
      ;;
    --no-tty) use_tty=false; shift ;;
    --verbose|-v) chat_args+=(--verbose); shift ;;
    --without-skill|--no-web) chat_args+=("$1"); shift ;;
    --prompt|--model|--base-url|--api-key-env|--max-tokens|--max-iterations|--solver-python)
      (($# >= 2)) || fail "Укажите значение для $1."
      chat_args+=("$1" "$2")
      shift 2
      ;;
    --trace-dir|--trace-dir=*)
      fail 'Каталог на хосте задаётся через --name и --traces-root; --trace-dir настраивается автоматически.'
      ;;
    *) fail "Неизвестный параметр: $1. Справка: --help." ;;
  esac
done

[[ -n "$session_name" && "$session_name" != '.' && "$session_name" != '..' && "$session_name" != */* ]] ||
  fail 'Имя сеанса должно быть одним именем папки, без /, . или ...'
[[ -f "$env_file" ]] || fail "Не найден env-file: $env_file. Укажите --env-file."
command -v docker >/dev/null 2>&1 || fail 'Docker не найден в PATH.'

# Resolve custom paths relative to the caller, independent of the script's location.
env_file=$(cd -- "$(dirname -- "$env_file")" && printf '%s/%s' "$PWD" "$(basename -- "$env_file")")
mkdir -p -- "$traces_root"
traces_root=$(cd -- "$traces_root" && pwd -P)
host_dir="$traces_root/$session_name"
[[ ! -e "$host_dir" && ! -L "$host_dir" ]] || fail "Папка уже существует: $host_dir. Выберите другое --name."
mkdir -- "$host_dir"

docker_args=(run --rm -i)
if [[ "$use_tty" == true && -t 0 && -t 1 ]]; then
  docker_args+=(-t)
fi
docker_args+=(
  --env-file "$env_file"
  --user "$(id -u):$(id -g)"
  -e PYTHONUTF8=1 -e PYTHONIOENCODING=utf-8
  --volume "$skill_dir:/skill:ro"
  --volume "$host_dir:/traces:rw"
  --entrypoint /opt/hermes/.venv/bin/python
  "$image" /skill/scripts/chat.py
  --solver-python /opt/ar12/.venv/bin/python
  --trace-dir /traces/session
  "${chat_args[@]}"
)

printf 'Трейсы на хосте: %s/session/\n' "$host_dir" >&2
exec docker "${docker_args[@]}"
