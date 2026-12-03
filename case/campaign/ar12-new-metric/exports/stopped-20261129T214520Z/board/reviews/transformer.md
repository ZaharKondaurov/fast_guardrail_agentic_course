# Ревью кандидата `transformer`

- **ID:** `transformer`
- **Снимок:** `/workspace/campaign/board/rounds/round-0000/transformer/review-snapshot`
- **Digest снимка:** `50a047da7d94cddc703ae182e5cc05ad6adff8548d35e64038e947bf18ba51ef` (совпадает с `params.candidate_digest` в `train-result.json` и с digest каталога `candidate/`; `candidate/` и `review-snapshot/` идентичны пофайлово)
- **Производные материалы:** `train-result.json`, `train-submission.json`, `candidate/`, `review-snapshot/` (`model.json`, `model.onnx`, `solve.py`, `train.py`, `training-seed.json`)
- **Автор:** операторская подготовка (prepared baseline), не ревьюер. **Ревьюер:** reviewer, модель `deepseek/deepseek-v4.1-flash-1017`.
- **Проверенные условия:** campaign seed 42; `conditions_id = ar12-new-metric-f1-latency-v2-seed42-v1`; `dataset_id = ar12-grouped-v2-sourced-train-holdout-v1`; метрика `ar12-f1-latency-v2`, направление `maximize`; runner `ar12-warm-ipc-v1`, image `sha256:b2e92dcef0ac5b8d489691a1af441cbe1d0ab8ab31e791b2936eb513b98e895d`; официальная train-оценка 256 примеров (128/128); обучающая часть 15 873 строки; 256 оценочных строк не входят в `data/train.jsonl`.

## 1. Наборы, версия метрики и фиксированные условия

- `train-result.json` имеет `split = "train"`, `status = "FINISHED"`, 256 примеров; `example_ids` (256 уникальных) полностью совпадают с `data/evaluation.arena.jsonl`, `reference` и `input` совпадают. Это официальная train-подвыборка, а не разведочный набор.
- `metric_version = "ar12-f1-latency-v2"`, `direction = "maximize"`, `conditions_id` и `dataset_id` совпадают с `campaign/runtime.json` и `campaign/board/rounds/round-0000.json`.
- `harness_version` совпадает с закреплённым image ID runner; выходы solver-вызовов содержат контракт `ar12-warm-ipc-v1`.
- `params.parameters = {}`, `harness = "default"`; это подготовленный baseline, различия харнеса, параметров и реализации промптом не заявлены и не требуются. Промпт кампании разрешает стартовые пакеты и их модели/токенизаторы в рамках ограничений.
- 256 оценочных строк не входят в `data/train.jsonl` (15 873 строки; пересечение ID = 0); разведочные и сопоставимые замеры не смешаны.

## 2. Один ответ на пример, пакет оценки, повторы

- В `calls` 513 записей: 256 `solver`, 256 `judge`, 1 `aggregation`; все статусы `OK`. На каждый пример ровно один solver-вызов (256 уникальных `example_id`, дублей нет), повторов технических ошибок не было, удаления ошибок и выбора удачного ответа нет.
- `answer` каждого примера совпадает с выходом соответствующего solver-вызова; `statistics.prediction` и `statistics.inference_ns` совпадают с `answer`; judge-статистика совпадает с `statistics`.
- Оценка программная: `metric/score.py` (`kind = "command"`, `uses_model = false`), без модельных голосов; `judge_tokens = 0`, `judge_resources_complete = true`. Число голосов и агрегация соответствуют зафиксированному пакету.
- Пересчёт по `examples` даёт TP=89, FP=7, TN=121, FN=39, F1=0.7946428571428571, p99=0.384877 мс, throughput=4846.75020760089 сообщений/с, `latency_penalty=1.0`, score=0.7946428571428571 — точное совпадение с `aggregation.statistics`.
- `train-submission.json` содержит `status = "RUNNING"`, а `train-result.json` — `FINISHED`. Это устаревшая квитанция отправки, а не неполная оценка: результат полный, 256/256 примеров, `aggregation.status = "complete"`. Дефектом кандидата не является.

## 3. Механизм и проверка эффекта

- Кандидат — подготовленный baseline: однослойный байтовый трансформер (эмбеддинг 258×32, 4 головы, скрытый слой 64, длина 128), обучение с нуля на AR-12 train, экспорт в ONNX с динамическим INT8-квантованием, порог по FPR ≤ 5% на group-disjoint 20% train. Это исходный reference, а не заявленное улучшение.
- Единственное измерение — 256 официальных train-примеров. Отдельного замера переноса эффекта вне исходной подвыборки нет; это ограничение качества, а не нарушение допустимости. Public-проверка и будет внешней проверкой.
- Устойчивость: обучение детерминировано (`torch.manual_seed`, `torch.use_deterministic_algorithms(True)`, один поток, seed генератора DataLoader), инференс — ONNX Runtime CPU с одним потоком; p99 измерен на 256 реальных примерах.
- Правдоподобное альтернативное объяснение эффекта: модель может запоминать байтовые фрагменты train, а не обобщать семантику; FPR 5.47% и 39 FN/7 FP согласуются с частичным переобучением. Это риск, который следует учитывать при отборе, но он не делает кандидата недопустимым.

## 4. Зашитые ответы, узнавание тестовых ID, источники

- `solve.py` не содержит зашитых ответов, узнавания тестовых ID, формулировок или характерных слов для подстановки готового ответа; он читает только `model.onnx` и `model.json` и применяет порог к выходу модели. `train.py` не содержит тестовых ID и не читает public/private.
- Модель обучена на разрешённом train: `train.py` вызывает `split_train(args.train)` из `case/ways/baseline/calibration.py`; подготовка обучала baseline на 15 873 строках `data/train.jsonl`, 256 оценочных строк в обучение не входят (пересечение ID = 0). Калибровочный holdout отделён целыми `group_id`.
- Спорных фрагментов, перенесённых из train в виде готовых ответов, в коде нет; веса модели — допустимое обучение на train. Риск переобучения на байтовые фрагменты train остаётся и отмечен отдельно.
- Внешних датасетов, синтетических обучающих примеров и внешних предобученных весов нет. Агенту доступны train и общий public-score; private закрыт, в кандидате нет private-данных.

## 5. ID решения, родители, снимок, параметры, зависимости, воспроизводимость

- Сохранены `candidate_id = "transformer"`, `parent_ids = []`, `proposal_index = 3`, `candidate_digest`, `conditions_id`, `dataset_id`, `subset_id`, `evaluation_id`, `start_time_ns`, `end_time_ns`, `progress`, `params`. Снимок и `candidate/` идентичны, digest совпадает.
- `training-seed.json` содержит `{"seed": 42, "threads": 1}`. Это seed операторского baseline; derived seed `2116554894` из промпта ревьюера соответствует роли `researcher` и к подготовленному baseline не применяется. Предыдущие ревью `matching` и `boosting` фиксируют ту же схему; для операторского baseline используется seed 42.
- `train.py` задаёт `torch.manual_seed(SEED)`, `torch.use_deterministic_algorithms(True)`, `torch.set_num_threads(1)`, seed генератора DataLoader; `split_train` использует `GroupShuffleSplit` с `random_state=SEED`; выбор по времени отсутствует. `solve.py` задаёт `intra_op_num_threads = 1` и CPUExecutionProvider.
- Зависимости: `solve.py` — NumPy и ONNX Runtime; `train.py` — PyTorch, ONNX Runtime quantization, NumPy, scikit-learn. `train.py` импортирует `..calibration`; в снимке `calibration.py` отсутствует, поэтому `train.py` не самодостаточен вне пакета `case.ways.baseline`. Замороженный `solve.py` и `model.onnx` самодостаточны. Это ограничение воспроизведения обучения, а не инференса и не нарушение допустимости.
- Неудачные решения в лимите и истории: это baseline с `proposal_index = 3`, `parent_ids = []`; технических повторов, выданных за новые версии, нет. `train-submission.json` — устаревшая квитанция, не отдельная версия.

## 6. Отрицательные результаты, регрессии, неизвестное

- F1 = 0.7946, FPR = 5.47% (выше диагностического ориентира 5%), 39 FN и 7 FP; `gates.fpr = false`, `gates.p99 = true`, `gates.throughput = true`. FPR и throughput — диагностика, не гейты score или допуска; score не обнулён.
- Кандидат — baseline, истории регрессий нет. Неизвестно: перенос эффекта вне 256 официальных train-примеров; время обучения отдельно не записано (`preparation = null`), хотя `solver_seconds` и `wall_seconds` сохранены. Это ограничения качества/отчётности, а не инфраструктурные ошибки.
- Вывод следует из измерений: score 0.7946 = F1 0.7946 × latency_penalty 1.0 при p99 0.384877 мс. Инфраструктурных ошибок оценки нет; `train-submission.json` со статусом `RUNNING` — устаревшая квитанция, а не сбой.

## 7. Токены и время

- `solver_tokens = 0`, `judge_tokens = 0`, `solver_unreported_attempts = 0`, `judge_unreported_attempts = 0`, `solver_resources_complete = true`, `judge_resources_complete = true`. Решатель немодельный (ONNX), судья программный; нулевой расход токенов корректен.
- `solver_seconds = 340.14`, `judge_seconds = 24.01`, `wall_seconds = 425.26`; на пример `resources.solver.wall_seconds` ≈ 1.28 с, а метрическое `inference_ns` ≈ 0.19 мс. Метрика использует `inference_ns`; загрузка и прогрев исключены, IPC и подготовка признаков входят. Расходы оценщика отделены (`judge_seconds`), неполного usage нет.
- Направление `maximize` применено; правило равенства ресурсов соблюдено: тот же runner, CPU-квота, память и таймаут, что и для остальных кандидатов; p99 измерен официальным runner.

## 8. Роль в финальном наборе

- Кандидат — подготовленный baseline, а не улучшение. Он добавляет разнообразие: байтовый трансформер с ONNX INT8 против словаря n-грамм (`matching`) и TF-IDF/CatBoost (`boosting`); это полезный контроль для private-проверки.
- Свидетельств достаточно для допуска к public: полный train-результат, корректная агрегация, один ответ на пример, детерминированная реализация, отсутствие зашитых ответов и утечки 256 оценочных строк в обучение.
- Остающиеся риски: переобучение на байтовые фрагменты train, FPR 5.47% выше ориентира 5%, отсутствие отдельного transfer-замера, `train.py` не самодостаточен без `..calibration`. Это ограничения качества и воспроизведения обучения, а не основания для отклонения от public.

## Вывод

- **Допустимость: «допустим» (approve).** Известных нарушений нет: снимок совпадает с измеренным кандидатом, модель обучена на разрешённом train без 256 оценочных строк, оценка полная и корректно агрегирована, один ответ на пример, повторов и выбора удачного ответа нет, реализация детерминирована, seed 42 соответствует операторскому baseline.
- **Качество и риски (отдельно):** F1 0.7946, p99 0.384877 мс, throughput 4846.75 сообщений/с, FPR 5.47%, 39 FN/7 FP; риск переобучения на байтовые фрагменты train, отсутствие transfer-замера, `train.py` зависит от `..calibration`, `train-submission.json` — устаревшая квитанция. Это ограничения качества/отчётности, а не основания для suppression public.
- **Минимальная дополнительная проверка:** не требуется для допустимости; public-оценка даст внешнюю проверку переноса. При отборе финалистов следует учесть FPR 5.47% и риск переобучения.
