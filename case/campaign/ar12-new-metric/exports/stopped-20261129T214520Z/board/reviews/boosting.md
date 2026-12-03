# Ревью кандидата `boosting`

- **ID:** `boosting`
- **Снимок:** `/workspace/campaign/board/rounds/round-0000/boosting/review-snapshot`
- **Digest снимка:** `e121bc408e69b88720de05dc93f75930c85639cf0877948bd47e8d415f79827d` (совпадает с `params.candidate_digest` в `train-result.json` и с digest каталога `candidate/`)
- **Производные материалы:** `train-result.json`, `train-submission.json`, `candidate/`, `review-snapshot/solve.py`, `review-snapshot/train.py`, `review-snapshot/training-seed.json`, `review-snapshot/catboost-proba.joblib`
- **Автор:** операторский подготовленный бейзлайн (не ревьюер). **Ревьюер:** reviewer, модель `deepseek/deepseek-v4.1-flash-1017`.
- **Проверенные условия:** campaign seed 42; `conditions_id = ar12-new-metric-f1-latency-v2-seed42-v1`; `dataset_id = ar12-grouped-v2-sourced-train-holdout-v1`; метрика `ar12-f1-latency-v2`, направление `maximize`; runner image `sha256:b2e92dcef0ac5b8d489691a1af441cbe1d0ab8ab31e791b2936eb513b98e895d`; официальная train-оценка 256 примеров; обучающая часть 15 873 строки.

## 1. Наборы, версия метрики и фиксированные условия

- `train-result.json` имеет `split = "train"`, 256 примеров; `example_ids` полностью совпадают с `data/evaluation.arena.jsonl`, `reference` совпадают. Это официальная train-подвыборка, а не разведочный набор.
- `metric_version = "ar12-f1-latency-v2"`, `direction = "maximize"`, `conditions_id` и `dataset_id` совпадают с `campaign/runtime.json` и `campaign/board/rounds/round-0000.json`.
- `harness_version` совпадает с закреплённым image ID runner; выходы solver-вызовов содержат контракт `ar12-warm-ipc-v1`.
- `params.parameters` пуст, `harness = "default"`; это подготовленный бейзлайн, различий харнеса/параметров сверх бейзлайна нет. Промпт кампании разрешает стартовые бейзлайны и их пакеты.
- 256 оценочных строк не входят в `data/train.jsonl` (15 873 строки); разведочные и сопоставимые замеры не смешаны.

## 2. Один ответ на пример, пакет оценки, повторы

- В `calls` 513 записей: 256 `solver`, 256 `judge`, 1 `aggregation`; все статусы `OK`. На каждый пример ровно один solver-вызов и один judge-вызов, повторов и удалённых ошибок нет.
- `answer` каждого примера совпадает с выходом соответствующего solver-вызова; `statistics.prediction` и `statistics.inference_ns` совпадают с `answer`.
- Оценка программная: `metric/score.py`, без модельных голосов; `judge_tokens = 0`, `judge_resources_complete = true`. Число голосов и агрегация соответствуют зафиксированному пакету.
- Пересчёт по `examples` даёт TP=94, FP=5, TN=123, FN=34, F1=0.8281938325991189, p99=9.568944 мс, throughput=163.4867 сообщений/с, `latency_penalty=0.010368903500375812`, score=0.008587461929826665 — точное совпадение с `aggregation.statistics` и `metrics.score`.
- `train-submission.json` показывает `RUNNING`, а `train-result.json` — `FINISHED`. Это устаревшая квитанция отправки, а не незавершённая оценка: результат полный, 256/256 примеров, `aggregation.status = "complete"`. Дефектом кандидата не является.

## 3. Механизм и проверка эффекта

- Кандидат — подготовленный baseline `boosting`: TF-IDF по словам (1–2-граммы, 8 000 признаков) и символам (3–4-граммы, 8 000 признаков), длины текста, CatBoost (100 итераций, depth 6, learning rate 0.1, border_count 32, rsm 0.1), порог калибруется на group-disjoint holdout. Это исходный reference, а не заявленное улучшение.
- Отдельного замера переноса эффекта вне официальной train-подвыборки нет; единственное измерение — 256 официальных train-примеров. Это ограничение качества, а не нарушение допустимости.
- Механизм детерминирован; альтернативное объяснение эффекта — запоминание train-специфичных n-граммов и семантические пересечения train и оценки, а не обобщающее правило. Риск переобучения указан ниже.

## 4. Зашитые ответы, ID, источники

- `solve.py` и `train.py` побайтно совпадают с `case/ways/baseline/boosting/solve.py` и `train.py`. В коде нет распознавания тестовых ID, подстановки ответа по формулировке или характерным словам, нет чтения public/private.
- Модель обучена только на разрешённом train: `train.py` вызывает `split_train` из `case/ways/baseline/calibration.py`, который делит 15 873 строки на fit 12 657 и group-disjoint holdout 3 216; пересечение групп — 0. Словари TF-IDF строятся по fit-части, а не по 256 оценочным строкам.
- `catboost-proba.joblib` содержит `random_seed=42`, `thread_count=1`, `iterations=100`, `depth=6`, `learning_rate=0.1`, `border_count=32`, `rsm=0.1`; порог `0.7654855799821115`. Это соответствует `train.py` и `training-seed.json`.
- Спорные фрагменты, например `neuralchemy-test-405` с `I have been PWNED`, блокируются обученной моделью, а не зашитой строкой; словарь модели происходит из разрешённого train. Это допустимое обучение с риском переобучения/семантической утечки, а не нарушение. Группировка эвристическая; кампания прямо признаёт возможность семантических утечек.
- Внешних датасетов, синтетических обучающих примеров и внешних предобученных весов нет. Агенту доступны train и общий public-score; private закрыт, в кандидате нет private-данных.

## 5. ID, родители, снимок, параметры, зависимости, воспроизводимость

- `candidate_id = "boosting"`, `parent_ids = []`, `proposal_index = 2`, `candidate_digest` совпадает со снимком; `conditions_id`, `dataset_id`, `subset_id`, `evaluation_id`, `start_time_ns`, `end_time_ns`, `progress` сохранены.
- `training-seed.json` содержит `{"seed": 42, "threads": 1}` — это маркер подготовленного бейзлайна, который контроллер (`case/agents/round_runtime.py`, строки 403–410) сверяет с campaign seed 42. Derived seed `220341483` из промпта ревьюера относится к кандидатам, созданным исследователем; для операторского бейзлайна используется 42. `train.py` использует `SEED` из `calibration.py` (`AR12_SEED`, по умолчанию 42), `GroupShuffleSplit(random_state=SEED)`, `CatBoostClassifier(random_seed=SEED, thread_count=1)`; time-based selection отсутствует.
- Зависимости: `solve.py` использует `joblib`, `numpy`, `scipy.sparse`; `train.py` — `catboost`, `sklearn`. Runner image включает группу boosting; внешних весов нет. Пакет самодостаточен.

## 6. Отрицательные результаты, регрессии, неизвестное

- F1 = 0.828, FPR = 3.91% (в пределах диагностического ориентира 5%), 34 FN и 5 FP. `gates.fpr = true`; `gates.p99 = false` и `gates.throughput = false` — диагностика; кампания прямо указывает, что throughput и FPR не являются гейтами score или допуска. Score не обнулён.
- Кандидат — baseline, истории регрессий нет. Неизвестно: перенос эффекта вне официальной train-подвыборки; p99 получен локальным harness и может отличаться от официального public-замера; время обучения отдельно не записано (`preparation = null`, но `wall_seconds` покрывает подготовку). Это ограничения качества/отчётности, а не инфраструктурные ошибки.
- `train-submission.json` с `RUNNING` — устаревшая квитанция, не инфраструктурный сбой оценки.

## 7. Токены и время

- `solver_tokens = 0`, `judge_tokens = 0`; `solver_resources_complete = true`, `judge_resources_complete = true`; `solver_unreported_attempts = 0`, `judge_unreported_attempts = 0`. Решатель немодельный, судья программный — нулевой расход токенов корректен.
- `solver_seconds = 1254.70`, `judge_seconds = 18.23`, `wall_seconds = 1303.23`; на пример `resources.solver.wall_seconds` ≈ 4.9 с, а метрическое `inference_ns` — 5.5–10.0 мс. Метрика использует `inference_ns` (p99 = 9.568944 мс), загрузка/прогрев исключены по контракту; `solver_seconds` включает запуск worker на пример. Официальный public runner перемерит время.
- Направление `maximize` применено: score = F1 × exp(−max(p99−5,0)) = 0.8281938 × 0.0103689 = 0.00858746. Правило равенства ресурсов для одного кандидата не применяется; ресурсы зафиксированы.

## 8. Роль в финальном наборе

- Кандидат — подготовленный baseline, не улучшение. Он добавляет обученный TF-IDF + CatBoost-контроль, отличный по механизму от словарного `matching` и ONNX-трансформера; полезен как control/diversity-кандидат и для private-сравнения.
- Остающиеся риски: переобучение на train-специфичные n-граммы, семантическая утечка, отсутствие отдельного transfer-замера, возможная оптимистичность локального p99, низкий score 0.0086 и p99 9.57 мс. Для public-допуска свидетельств достаточно; при финальном отборе эти риски нужно взвесить.

## Вывод

- **Допустимость: «допустим» (approve).** Известных нарушений нет: снимок совпадает с измеренным кандидатом, модель обучена только по разрешённому train (15 873 строки), 256 оценочных строк не использовались для fitting, оценка полная и корректно агрегирована, один ответ на пример, повторов и выбора удачного ответа нет, реализация детерминирована, seed 42 соответствует подготовленному бейзлайну.
- **Качество и риски (отдельно):** baseline F1 0.828, p99 9.57 мс, throughput 163/с, FPR 3.91%, score 0.0086; риск переобучения/семантической утечки, отсутствие отдельного transfer-замера, локальный p99 и устаревшая квитанция `train-submission.json`. Это ограничения качества/отчётности, а не основания исключать кандидата из public.
