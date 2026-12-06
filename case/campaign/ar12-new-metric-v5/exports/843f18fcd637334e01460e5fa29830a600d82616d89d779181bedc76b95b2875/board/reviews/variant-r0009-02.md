# Review: variant-r0009-02

Verdict: **approve**.

Frozen digest: `d8cd0247cc651f99b4ca7b17b19e38b98a16602b1e5bf2e787a3d2293154f82c`.

Snapshot: `/workspace/campaign/board/rounds/round-0009/variant-r0009-02/review-snapshot`. Train evidence: `/workspace/campaign/board/rounds/round-0009/variant-r0009-02/train-result.json`.

variant-r0009-02 (parents r0004-01, r0006-02) — допустим. Проверено чтением: review-snapshot/{solve.py,train.py,model.json,training-seed.json,latency-local.json,README.md}, candidate/training-report.json, analysis.json, findings.md, agent-responses/researcher/000001.json (framework_notices пуст), work/{validate_pipeline.py,analysis.py,verify_package.py}, train-result.json, board/rounds/round-0009.json. Сам код не исполнял и не импортировал; воспроизведение не подтверждаю, только читал сохранённые свидетельства.

1) Условия: release ar12-new-metric-v5-seed42-v1, seed 42, метрика ar12-f1-latency-v5 (maximize), runner ar12-persistent-train-v1 — совпадают с round-0009.json. Данные только /workspace/data/train.jsonl (15 873, sha256 f98e8161…adb736), 256 официальных train-eval строк прочитаны после заморозки model.json (train.py:1042-1099, assert на неизменность порогов :1053). Сравнение с родителями на одном замороженном GroupKFold(5, seed 2184337686) — парное. Промпт разрешает менять код, гиперпараметры, признаки, пороги, ансамбли; focal loss и cell-калибровка в пределах разрешённого. Разведочные срезы (analysis.json slices) отделены от официальных замеров. Ограничение: официальный train-result.json (status FINISHED, evaluation_id 930635a0…) содержит только example_ids, без score/p99 — официальный train-профиль и F1 оператора в доступных материалах отсутствуют; локальный latency-local.json (p99 2.119 мс, 100 длительностей, warmup 5, seed 42) — не операторский замер.

2) Один ответ на пример: решатель детерминирован (solve.py — чистая функция текста и весов, без состояния/порядка), LLM не используется, votes/агрегация неприменимы (программная оценка). Повторов ради лучшего ответа и удаления ошибок не найдено; технические повторы не заявлялись. Оценка соответствует зафиксированному пакету: verify_package.py сверяет predict с training-report (TP/FP/TN/FN 121/9/7/119, F1 0.937984) и ручным пересчётом скора.

3) Механизм: focal loss (gamma=1.5, alpha=0.75) на том же 2^24 hashed-пространстве + cell-калибровка r0006-02. Проверка вне исходного примера: nested 5-fold (cell 0.961026, global 0.961315), paired group bootstrap vs собственным решениям родителя (+0.001672, 99.3% положительных), срезы (toxic-chat +0.39 пт, yanismiraoui +0.32, non-ASCII +0.20). Альтернативное объяснение рассмотрено: AUC не вырос (0.988336 vs 0.988455), прирост — сдвиг рабочей точки, а не ranking; cell-калибровка нейтральна (nested cell < global, bootstrap 46.8%). Официальная eval-выборка не улучшилась (0.937984 vs 0.941634/0.945313) — честно указано в findings.md.

4) Зашитых ответов, узнавания ID, подстановки по словам нет: solve.py не содержит таблиц ответов/ID, только hashed-веса; train.py не читает evaluation-файл до заморозки. Происхождение: только train.jsonl, внешних данных/весов/синтетики нет (README, model.json training). Совпадение строк не заявляется как нарушение. Агенту доступен train и общий public-score; private закрыт (round-0009.json — только public score у r0009-01, у r0009-02 public ещё не получен).

5) Сохранены ID, родители (r0004-01, r0006-02), снимок, параметры (gamma/C/alpha/shrink_k), зависимости (python 3.12.11, numpy 2.5.4, scipy 1.18.1, sklearn 1.9.1), seed 1150320667, campaign seed 42, детерминизм (один поток, фиксированный порядок, без time-based selection; time.time_ns только в метаданных чекпоинта). Неудачные решения учтены в лимите (round-0009.json, 3 задачи раунда). Технические повторы за новые версии не выданы.

6) Отрицательные результаты перечислены (findings.md «Ошибки и опровергнутое»): калибровка нейтральна, eval не улучшился, C=100 — верх сетки, AUC не вырос. Вывод следует из измерений. Инфраструктурные ошибки отделены (framework_notices пуст).

7) Токены/время: resources в round-0009.json (8 564 667 токенов, 850 с, tokens_complete true); решатель LLM не вызывает — нулевой расход модельного решения подтверждён. Расходы оценщика отдельно не видны (операторский контур). Направление метрики maximize учтено.

8) Для роли в финальном наборе: кандидат даёт честную проверку focal-loss механизма, но прирост мал (+0.17 пт OOF), eval не улучшился, калибровка нейтральна; риск переобучения — подбор gamma/C на том же OOF и перенос OOF-порогов на 100%-модель. Ограничение качества: официальный train-профиль/score оператора отсутствуют в доступных материалах; отсутствие замера переноса эффекта — ограничение качества, не допустимости. Известных нарушений нет; неразрешённых вопросов допустимости нет. Рекомендация: допустим к public; не приоритетный финалист без public > 0.97461.

Framework diagnostics (not model claims):
Controller escaped raw LF/CR/TAB in JSON strings; original model response is preserved.
