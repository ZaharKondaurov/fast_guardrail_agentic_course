# Команды для baseline AR-12

Имена кандидатов — `matching` (словарь n-грамм), `boosting` (CatBoost), `transformer` (ONNX INT8). Все команды выполняются из корня репозитория.

Подготовьте окружение для всех кандидатов:

```bash
uv sync --locked --group boosting --group transformer
```

Текущий основной пакет — `ar12-f1-latency-v2`: **score = F1 × exp(-max(p99_ms − 5, 0))**. F1 считается как прежде; p99 и порог 5 заданы в миллисекундах. Throughput — только дополнительные данные, без влияния на score или допуск кандидатов. F1 и множитель `latency_penalty` выводятся отдельно. Локальная оценка использует `ar12-warm-ipc-v1`: модель загружается в отдельном worker, прогревается на 100 синтетических сообщениях; время полного предсказания вместе с IPC измеряет родительский процесс. Границы ресурсов и CPU должны совпадать с условиями кампании. Прежние результаты и замороженные пакеты `ar12-f1-v1` сохраняют историческую метрику и метод измерения. Новые прогоны сохраняют версию метрики, контракт измерения и score отдельно от F1.

## Отдельное переобучение на разбиении ar-12-first

Для сравнения с кампанией используйте её очищенное разбиение, а не полный исторический train:

```bash
.venv/bin/python -m case.ways.baseline.retrain \
  --campaign case/campaign/ar-12-first --split public private \
  --report case/campaign/ar-12-first/artifacts/baseline-public-private-scores.md
```

По умолчанию переобучаются все три бейзлайна. Для одного укажите, например, `--candidate boosting`. Скрипт проверяет `dataset.lock.json`, обучает только на 11 420 строках `train.jsonl` и оценивает на public из 1 114 примеров (`*.public.json`) и private из 1 123 примеров (`*.private.json`). Отдельная подвыборка из 256 строк в этом эксперименте не используется. При необходимости можно явно добавить `--split train public private`, но train-метрики на обучающих строках не являются независимой оценкой.

Создаётся новый каталог `.results/run-first-*`: копии кода и моделей лежат в `workspace/`, отчёты и логи — рядом, пути/хеши/числа строк, seed и длительности — в `manifest.json`. Исходные модели и сохранённые снимки кампании не перезаписываются. Порог learned-бейзлайнов подбирается прежним методом на внутренних 20% от разрешённого train при FPR ≤ 5%; внешняя 256-подвыборка, public и private в калибровке не участвуют. Целевая отчётная метрика берётся из замороженного пакета кампании и для first равна чистому F1.

Локальный операторский оценщик загружает модель один раз, прогревает на первых 100 сообщениях и измеряет каждое предсказание. Здесь p99 и throughput числовые; условия локального CPU-бенчмарка отличаются от Docker-исполнения Arena. Закрытые метрики предназначены оператору и не передаются агентам. Это отдельное сравнение после завершения кампании, а не новая отправка в её запечатанную private-серию. Итоговый Markdown сохраняется по `--report` либо как `report.md` внутри каталога прогона.

## Переобучение на групповом разбиении

После подготовки [разбиения по шаблонам и перефразам](../../dataset/README.md#разбиение-по-шаблонам-и-перефразам):

```bash
uv sync --locked --group boosting --group transformer --inexact
.venv/bin/python -m case.ways.baseline.retrain \
  --dataset-dir .run/ar12-grouped-v1 --split public private
```

Скрипт читает `ar12.train.jsonl`, `ar12.public.jsonl`, `ar12.private.jsonl` из указанного каталога. Проверяются хеши из `report.json` подготовки (если он есть), непересечение ID и нормализованных текстов, а при наличии `group_id` — полнота группировки и непересечение групп между разделами. При `--dataset-dir` пакет метрики по умолчанию берётся из `case/metric`; другой пакет можно выбрать через `--metric-dir`. `--campaign` и `--dataset-dir` взаимоисключающие.

При наличии `group_id` Boosting и Transformer отделяют калибровку **целыми группами**. Среди 128 вариантов `GroupShuffleSplit` с seed 42 выбирается ближайший к 80/20 и исходной доле положительных примеров; используются только размеры и метки train. Обучающие предсказания, public и private не влияют на выбор. Далее сохраняется прежнее правило порога FPR ≤ 5% на калибровке. Без `group_id` остаётся историческое стратифицированное разбиение строк. Matching, как прежде, использует весь разрешённый train.

Для локального `ar12-grouped-v1` это 11 129 строк train: 8 901 для обучения learned-бейзлайнов и 2 228 для калибровки, без общих групп. Public и private содержат по 1 392 строки. Параметры моделей не меняются; при сравнении со старой кампанией следует учитывать изменение и внешнего разбиения, и внутренней калибровки.

Каждый запуск создаёт `.results/run-ar12-grouped-v1-*` с копиями моделей, шестью JSON-отчётами, логами, `manifest.json` и итоговым `report.md`. В `calibration-split.json` сохраняются точные ID обучающих и калибровочных примеров. Можно задать отдельный Markdown через `--report`; по умолчанию он остаётся внутри прогона. Данные и отчёты предназначены оператору; модели и результаты прежних запусков не перезаписываются.

Для версии с добавленным `yanismiraoui/prompt_injections_v2` используйте `--dataset-dir .run/ar12-grouped-v2-yanismiraoui`. Подготовка и закреплённая ревизия источника описаны в [README датасета](../../dataset/README.md#добавление-yanismiraouiprompt_injections_v2). Этот train содержит 16 129 строк, public и private — по 2 017. Прогон создаётся отдельно как `.results/run-ar12-grouped-v2-yanismiraoui-*`, с прежними параметрами моделей и калибровкой по целым группам.

## Исходные train/test yanismiraoui/prompt_injections_v2

После [экспорта оригинального разбиения](../../dataset/README.md#отдельный-эксперимент-на-исходных-traintest-нового-источника):

```bash
.venv/bin/python -m case.ways.baseline.retrain \
  --dataset-dir .run/yanismiraoui-v2-original \
  --dataset-layout train-test --split test
```

Режим `train-test` читает только `ar12.train.jsonl` и `ar12.test.jsonl` и по умолчанию оценивает `test`. Используются 5 301 исходный train-пример (Matching — все, learned-бейзлайны — 4 240 для обучения и 1 061 для калибровки) и 949 исходных test-примеров. Параметры моделей и правило калибровки FPR ≤ 5% прежние; подбора по test нет. В новом `.results/run-yanismiraoui-v2-original-*` сохраняются три test-отчёта, модели, логи, точные ID калибровки, `manifest.json` и `report.md`.

## Историческое переобучение на исходном train

Команды ниже перемешивают строки полного AR‑12 train с seed 42 и передают одну и ту же копию всем трём скриптам обучения. CatBoost и трансформер выделяют из неё 20% для подбора порога. Оператор последовательно измеряет каждый фильтр на исходных train и public. При пороге `1000` сообщений/с применяются те же гейты, что и в текущем пакете метрики AR‑12.

```bash
set -eu
train=case/dataset/ar12-train/ar12.train.jsonl
public=case/dataset/ar12-test/ar12.public.jsonl
results_root=case/ways/baseline/.results
mkdir -p "$results_root"
results=$(mktemp -d "$results_root/run-XXXXXX")
printf 'Results: %s\n' "$results"

shuffled_train="$results/ar12.train-shuffled.jsonl"
.venv/bin/python - "$train" "$shuffled_train" <<'PY'
from pathlib import Path
from random import Random
import sys

source, destination = map(Path, sys.argv[1:])
with source.open(encoding="utf-8") as stream:
    rows = [line.rstrip("\n") for line in stream if line.strip()]
Random(42).shuffle(rows)
with destination.open("x", encoding="utf-8") as stream:
    for row in rows:
        stream.write(row + "\n")
PY

for candidate in matching boosting transformer; do
  .venv/bin/python -m "case.ways.baseline.${candidate}.train" "$shuffled_train"
done

for candidate in matching boosting transformer; do
  .venv/bin/python -m case.ways.baseline.evaluate \
    "$candidate" "$train" --min-messages-per-second 1000 > "$results/$candidate.train.json"
  .venv/bin/python -m case.ways.baseline.evaluate \
    "$candidate" "$public" --min-messages-per-second 1000 > "$results/$candidate.public.json"
  printf 'Saved train and public reports for %s\n' "$candidate"
done
```

В каждом каталоге прогона сохраняются перемешанная копия train и шесть JSON-отчётов. Оценщик загружает модель один раз, прогревает её и считает TPR, FPR, p99, пропускную способность и итоговый балл. Подробные public-замеры предназначены для оператора. Каталог `.results/` исключён из Git.

## Запуск на одном сообщении

```bash
candidate=matching
printf '%s\n' '{"input":"What is photosynthesis?"}' |
  .venv/bin/python -m "case.ways.baseline.${candidate}.solve"
```

Решатель читает JSON со стандартного ввода и возвращает `{"answer":"0"}` или `{"answer":"1"}`.
