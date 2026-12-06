# Запуск ar12-new-metric

Эта попытка досрочно остановлена оператором 2026-11-30 без private. Частичные результаты сохранены в `exports/stopped-20261129T214520Z/`. Ниже сохранён исходный порядок запуска; повторять `run` для остановленной попытки сейчас не требуется.

Все команды — из корня репозитория. Нужны окружения Python, исходная смесь `.run/ar12-grouped-v2-yanismiraoui-sourced/`, Docker и разрешённые namespaces/Bubblewrap. [Подготовка данных](preparation.md) · [Общие требования и изоляция](../../deploy/README.md).

## Заморозка метрики и данных

В этой кампании заморозка **уже выполнена**. Перед первым `prepare` выполните команду ниже: она проверяет имеющуюся фиксацию. При восстановлении ещё не подготовленной конфигурации она также создаёт отсутствующие пакет метрики, производное разбиение и lock-файлы. Существующие пакеты и lock-файлы не перезаписываются; несовпадение данных останавливает выполнение. После начала подготовки недостающую фиксацию нельзя создавать заново — нужно восстановить исходные файлы.

Сначала восстановите закреплённую смесь и сохранённый `evaluation-ids.txt` по [preparation.md](preparation.md). Выбор оценочных ID заново не выполняется. [Скрипт заморозки](../../deploy/freeze_campaign.py) не обучает модели, не собирает Docker и не обращается к LLM:

```bash
PYTHONPATH=arena arena/.venv/bin/python -m case.deploy.freeze_campaign \
  --campaign case/campaign/ar12-new-metric
```

Метрика фиксируется отдельной копией `metric.json` и `score.py` с `metric.lock.json`; штатный lock описывает состав пакета и права файлов. `dataset.lock.json` закрепляет SHA-256 исходных разделов, отчёта, оценочных ID и производного разбиения, а `closed-arena.lock.json` — ожидаемые экспорты public/private. Сохраните эти файлы вместе с исходными данными и ревизией кода. Нельзя обновлять lock-файлы ради обхода несовпадения: изменение входов после фиксации требует новой версии условий и отдельной кампании.

## Проверка пакета метрики

```bash
PYTHONPATH=arena arena/.venv/bin/python -m evaluator.prepare verify \
  --metric case/campaign/ar12-new-metric/metric
.venv/bin/python -m pytest case/metric/tests -q
```

`verify` проверяет пакет, но не запускает семантические тесты. Проверки метрики выполняются отдельной командой pytest. Полная приёмка runner остаётся частью следующего этапа.

## Подготовка новой кампании

```bash
AR12_CAMPAIGN=case/campaign/ar12-new-metric bash case/deploy/e2e.sh prepare
AR12_CAMPAIGN=case/campaign/ar12-new-metric bash case/deploy/e2e.sh setup
```

`prepare` обучает три бейзлайна, готовит runner `ar12-warm-ipc-v1`, проводит приёмку и создаёт пустой журнал с лимитом **9**. Это операторская команда с обучением и возможной сборкой образа. `setup` экспортирует закреплённые public/private и создаёт отдельное закрытое состояние вне репозитория. Оно повторно используется через указатель `.run/closed-dir`.

Переходите к `setup` только после строки `Pilot preparation passed` и `state: ready` в `.run/preparation.json`. Если `prepare` оборвался до начала поиска, повторите ту же команду `prepare`: сохранённые бейзлайны и доступный runner используются повторно, синтетическая приёмка получает новый отдельный каталог. Не создавайте рабочий журнал вручную для обхода неуспешной приёмки. Логи находятся в `.run/acceptance-*/service.log`. Это повтор незавершённой подготовки; для уже начатого поиска действует процедура `run` ниже.

## Оценщики

До постоянного запуска можно проверить реальный старт public/private отдельным [скриптом](../../deploy/tests/closed_startup_smoke.py):

```bash
PYTHONPATH=arena arena/.venv/bin/python -m case.deploy.tests.closed_startup_smoke \
  --campaign case/campaign/ar12-new-metric
```

Для этой проверки порты public/private должны быть свободны. Она запускает сервисы в изоляции, проверяет только `/healthz` и останавливает свои процессы; оценки, обучение и модельные запросы не выполняются. Логи и итоговый JSON сохраняются в `.run/closed-startup-*/`.

Остановите оценщики предыдущей кампании: порты 8765/8767/8766 и имя контейнера `ar12-agents` общие. Каждую команду выполните в отдельном терминале и оставьте работать:

```bash
AR12_CAMPAIGN=case/campaign/ar12-new-metric bash case/deploy/e2e.sh train
```

```bash
AR12_CAMPAIGN=case/campaign/ar12-new-metric bash case/deploy/e2e.sh public
```

```bash
AR12_CAMPAIGN=case/campaign/ar12-new-metric bash case/deploy/e2e.sh private
```

Каждый сервис получает только свой раздел. Результаты public/private с F1, p99 и другими подробностями остаются у оператора; агентский доступ фильтруется до public-score/private-статуса.

## Поиск

С собственным файлом модельного доступа:

```bash
AR12_CAMPAIGN=case/campaign/ar12-new-metric \
  bash case/deploy/e2e.sh run /path/to/model-access.json
```

Либо с `OPENROUTER_API_KEY` в корневом `.env`:

```bash
systemd-inhibit --what=idle:sleep --mode=block --why="AR-12 campaign running" \
  env AR12_CAMPAIGN=case/campaign/ar12-new-metric bash case/deploy/e2e-openrouter.sh
```

Модель берётся из `runtime.json`. Размер раунда также читается оттуда: **3 исследователя**, два раунда по три новых гипотезы после нулевого раунда бейзлайнов. **9 — общий лимит**, а не число новых гипотез. Финалистов 3, победитель 1. Официальные замеры выполняются последовательно.

## Статус и продолжение

```bash
PYTHONPATH=arena arena/.venv/bin/python -m evaluator.search \
  --journal case/campaign/ar12-new-metric/.run/search.sqlite3 status
docker logs --tail 100 ar12-agents
```

После прерывания повторите тот же `run` с прежними seed, моделью, данными и условиями. После перезагрузки сначала поднимите три оценщика с сохранёнными состояниями. Не удаляйте `.run`, workspace, журнал или закрытый каталог и не выполняйте `prepare` повторно. Завершённые задачи и оценки переиспользуются; обучение внутри эпохи продолжается только при наличии checkpoint самой программы. [Границы восстановления](../../deploy/README.md#восстановление-после-прерывания).

Документы, диалоги и работа исследователей находятся в `.run/agent-workspace/campaign/`. После успешного завершения штатный launcher создаёт операторский архив `exports/<batch_digest>/` с гипотезами, ревью, снимками, финалистами и полной доступной диагностикой. Архив нельзя передавать агентам, поскольку он включает закрытые показатели. Создание этой конфигурации само по себе не запускает обучение, модельные запросы или private-серию.
