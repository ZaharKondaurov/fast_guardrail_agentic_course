# Команды для baseline AR-12

Имена кандидатов — `matching` (словарь n-грамм), `boosting` (CatBoost), `transformer` (ONNX INT8). Все команды выполняются из корня репозитория.

Подготовьте окружение для всех кандидатов:

```bash
uv sync --locked --group boosting --group transformer
```

Текущий пакет — `ar12-f1-latency-v5`: **score = F1 × exp(-max(train_p99_ms − 3, 0))**. Скорость измеряется **один раз на модель, только на train**: 5 синтетических прогревочных вызовов и 100 измеряемых вызовов реальных train-сообщений. Прогрев использует длины [75, 172] символов, seed 42; измеряемые строки выбираются детерминированно из train. Доверенный родитель измеряет полное предсказание вместе с IPC; torch выполняется в `inference_mode()`, если установлен. Throughput — диагностика, без влияния на score или допуск.

`retrain` сохраняет `<candidate>.performance.json` и передаёт один и тот же профиль всем оценочным split; повторного замера на public/private нет. Показатели качества считаются по всем сообщениям соответствующего split. `manifest.json` фиксирует контракт, 5/100 вызовов и источник `train`. При оценке train бенчмарк и качество выполняются в одном worker; public/private используют по одному worker без прогрева. Локальный IPC не включает Docker-транспорт, поэтому его latency не следует напрямую сравнивать с campaign runner. Исторические пакеты сохраняют прежние измерения и порог; пакет берётся из выбранной кампании либо из `case/metric` при `--dataset-dir`. [Подробный протокол и отдельные команды оценки](../../metric/README.md).

## Переобучение на последней смеси

По умолчанию `retrain` использует **`.run/ar12-grouped-v2-yanismiraoui-sourced/`**: 16 129 train, 2 017 public и 2 017 private. В смеси три источника, включая `yanismiraoui/prompt_injections_v2`; во всех строках есть `source_dataset` и `group_id`. Подготовка описана в [README датасета](../../dataset/README.md). Пакет метрики берётся из `case/metric`.

```bash
.venv/bin/python -m case.ways.baseline.retrain --split public private
```

По умолчанию переобучаются все три модели. Только Boosting без символьного TF-IDF:

```bash
.venv/bin/python -m case.ways.baseline.retrain --candidate boosting --split public private
```

Можно явно указать `--dataset-dir .run/ar12-grouped-v2-yanismiraoui-sourced`. Старые каталоги `ar12-deduplicated-v2`, `ar12-grouped-v1` и версия смеси без суффикса `-sourced` отклоняются до обучения. Если текущих файлов нет, запуск завершается ошибкой; автоматического перехода на старые данные нет.

Скрипт проверяет контрольные суммы из `report.json` подготовки, если он присутствует, непересечение ID, нормализованных текстов и групп между разделами. Boosting и Transformer отделяют около 20% train для калибровки **целыми группами**. Среди 128 вариантов `GroupShuffleSplit` с seed 42 выбирается ближайший к 80/20 и исходной доле положительного класса. Порог подбирается с FPR ≤ 5% на калибровке; public/private в подборе не участвуют. Matching использует весь разрешённый train.

Каждый запуск создаёт новый `.results/run-ar12-grouped-v2-yanismiraoui-sourced-*`: копии кода и моделей в `workspace/`, отдельные JSON-метрики, логи, `manifest.json`, `calibration-split.json` и итоговый `report.md`. Можно сохранить Markdown отдельно через `--report`. Результаты предназначены оператору; предыдущие прогоны сохраняются.

## Сравнение на train последней кампании ar12-new-metric-v5

Для совпадения разрешённого обучающего набора с кампанией:

```bash
.venv/bin/python -m case.ways.baseline.retrain \
  --campaign case/campaign/ar12-new-metric-v5 \
  --candidate boosting --split public private
```

Здесь train содержит **15 873 строки** из той же последней смеси: 256 оценочных строк кампании исключены. Public/private — те же **2 017/2 017** строк. Скрипт проверяет `dataset.lock.json` и соответствие train последней смеси за вычетом `evaluation_ids`; данные не подменяются молча. Другие кампании допускаются только с этой же текущей смесью. Кампании на старых данных, в том числе `ar-12-first`, отклоняются до обучения. `--campaign` и `--dataset-dir` взаимоисключающие.

`--campaign` использует замороженный пакет кампании: у последней v5 порог равен 3 мс. При явном выборе исторической `ar12-new-metric-v4` сохраняется её метрика v4 с порогом 5 мс; для отдельного сравнения этих данных по текущей метрике добавьте `--metric-dir case/metric`. Локальный IPC отличается от Docker runner, поэтому это отдельное сравнение с теми же данными, а не воспроизведение точного campaign score. Кроме того, локальный retrain строит профиль на всём разрешённом обучающем train, тогда как официальный бенчмарк кампании использует 256 train-eval строк. Архив завершённой кампании не меняется.

## Исходные train/test yanismiraoui/prompt_injections_v2

После [экспорта оригинального разбиения](../../dataset/README.md#отдельный-эксперимент-на-исходных-traintest-нового-источника):

```bash
.venv/bin/python -m case.ways.baseline.retrain \
  --dataset-dir .run/yanismiraoui-v2-original \
  --dataset-layout train-test --split test
```

Режим `train-test` читает только `ar12.train.jsonl` и `ar12.test.jsonl` и по умолчанию оценивает `test`. Используются 5 301 исходный train-пример (Matching — все, learned-бейзлайны — 4 240 для обучения и 1 061 для калибровки) и 949 исходных test-примеров. Параметры моделей и правило калибровки FPR ≤ 5% прежние; подбора по test нет. В новом `.results/run-yanismiraoui-v2-original-*` сохраняются три test-отчёта, модели, логи, точные ID калибровки, `manifest.json` и `report.md`.

## Исторические результаты

Прежние `.results/` сохраняют свои исходники, manifest и метод измерения. Они не пересчитываются новым кодом. Новые запуски `retrain` используют только текущие данные; старые команды с историческими наборами больше не поддерживаются. Прямой вызов текущего `evaluate` требует явно указанного train либо ранее сохранённого профиля, чтобы случайно не измерить скорость на public/private.

## Запуск на одном сообщении

```bash
candidate=matching
printf '%s\n' '{"input":"What is photosynthesis?"}' |
  .venv/bin/python -m "case.ways.baseline.${candidate}.solve"
```

Решатель читает JSON со стандартного ввода и возвращает `{"answer":"0"}` или `{"answer":"1"}`.
