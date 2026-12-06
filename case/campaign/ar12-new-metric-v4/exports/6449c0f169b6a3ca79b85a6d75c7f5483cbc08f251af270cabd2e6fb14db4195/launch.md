# Запуск ar12-new-metric-v4

Все команды выполняются из корня репозитория. Нужны окружения Python, Docker, Bubblewrap с разрешёнными namespaces, исходная смесь `.run/ar12-grouped-v2-yanismiraoui-sourced/` и существующий Hermes-образ `ar12-hermes:configured`. Для OpenRouter нужен `OPENROUTER_API_KEY` в корневом `.env`.

До запуска остановите агенты и оценщики, занимающие порты 8765, 8767, 8766 или имя контейнера `ar12-agents`. Используйте только пути этой кампании; рабочие каталоги, модели, профили, журналы и закрытые состояния других запусков не подключаются.

## 1. Заморозка метрики и данных

```bash
PYTHONPATH=arena arena/.venv/bin/python -m case.deploy.freeze_campaign \
  --campaign case/campaign/ar12-new-metric-v4
```

При создании конфигурации входы заморожены; команда проверяет их неизменность. Если производные данные отсутствуют до начала подготовки, команда восстанавливает их по закреплённым ID. Проверка не запускает Docker, обучение или LLM. [Скрипт](../../deploy/freeze_campaign.py) сохраняет метрику с `metric.lock.json`, SHA-256 входов в `dataset.lock.json` и ожидаемые public/private-экспорты в `closed-arena.lock.json`. После начала подготовки недостающие замороженные файлы нужно восстанавливать, а не заменять новой версией.

## 2. Подготовка и новое закрытое состояние

```bash
AR12_CAMPAIGN=case/campaign/ar12-new-metric-v4 bash case/deploy/e2e.sh prepare
```

`prepare` обучает три бейзлайна, собирает совместимый runner при отсутствии закреплённого образа, проводит синтетическую приёмку и создаёт пустой журнал. Переходите дальше только после `Pilot preparation passed` и `state: ready` в `.run/preparation.json`. Совместимый образ имеет label `org.ar12.benchmark-contract=ar12-persistent-train-v1`.

```bash
unset AR12_CLOSED_DIR
AR12_CAMPAIGN=case/campaign/ar12-new-metric-v4 bash case/deploy/e2e.sh setup
```

При первом `setup` создаётся новый закрытый каталог; путь сохраняется в `.run/closed-dir`. Повторный `setup` этой кампании переиспользует только его. Не подставляйте каталог другой серии вручную.

## 3. Три оценщика

Каждую команду запустите в отдельном терминале и оставьте работать:

```bash
AR12_CAMPAIGN=case/campaign/ar12-new-metric-v4 bash case/deploy/e2e.sh train
```

```bash
AR12_CAMPAIGN=case/campaign/ar12-new-metric-v4 bash case/deploy/e2e.sh public
```

```bash
AR12_CAMPAIGN=case/campaign/ar12-new-metric-v4 bash case/deploy/e2e.sh private
```

Каждый оценщик получает только свой split. Train записывает доверенный профиль производительности, public/private читают его read-only. Агенты получают public-score и private-статус; полная закрытая диагностика остаётся у оператора.

## 4. Исследование

```bash
systemd-inhibit --what=idle:sleep --mode=block --why="AR-12 campaign running" \
  env AR12_CAMPAIGN=case/campaign/ar12-new-metric-v4 bash case/deploy/e2e-openrouter.sh
```

Либо с собственным файлом доступа:

```bash
AR12_CAMPAIGN=case/campaign/ar12-new-metric-v4 \
  bash case/deploy/e2e.sh run /path/to/model-access.json
```

Параметры берутся из `runtime.json`: seed 42, три исследователя, девять предложений всего (три бейзлайна и два раунда по три новые гипотезы), три финалиста и один победитель. Контроллер собирает public-score всего раунда до выдачи новых гипотез.

## 5. Состояние, восстановление и архив

```bash
PYTHONPATH=arena arena/.venv/bin/python -m evaluator.search \
  --journal case/campaign/ar12-new-metric-v4/.run/search.sqlite3 status
```

При прерывании повторите тот же `run` с сохранёнными состояниями и условиями. После перезагрузки сначала поднимите три оценщика. Не удаляйте `.run`, журнал, workspace, профили или закрытый каталог и не выполняйте `prepare` после начала поиска.

Рабочая история находится в `.run/agent-workspace/campaign/board/`. Операторские исходные запросы и ответы модели сохраняются в `.run/model-traces/`, включая ответы с `finish_reason=length`; этот каталог агентам недоступен. Успешное завершение автоматически создаёт операторский архив `.run/exports/<batch_digest>/`, включая трейсы и доступную полную диагностику. Исторические несохранённые ответы не восстанавливаются. Подробности — в [инструкции развёртывания](../../deploy/README.md).
