# Бейзлайны на разбиении ar-12-first: public и private

Это отдельный операторский эксперимент после завершения кампании. Использованы исходные алгоритмы `case/ways/baseline/{matching,boosting,transformer}`; модели переобучены заново на train кампании. Снимки, финалисты, журнал и результаты завершённой кампании не изменялись.

## Данные и условия

- **train:** 11420 примеров; `/home/zakhar/Homework/AITH/fast_guardrail_agentic_course/case/campaign/ar-12-first/.run/data/train.jsonl`.
- **public:** 1114 примеров; `/home/zakhar/Homework/AITH/fast_guardrail_agentic_course/case/dataset/ar12-deduplicated-v2/ar12.public.jsonl`.
- **private:** 1123 примеров; `/home/zakhar/Homework/AITH/fast_guardrail_agentic_course/case/dataset/ar12-deduplicated-v2/ar12.private.jsonl`.

Обучение и калибровка используют только train из 11 420 строк. Отдельная 256-подвыборка в этом прогоне не оценивается и в обучение не добавляется. Seed — 42. Matching обучается на всём переданном train; Boosting и Transformer выделяют внутренние 20% train для прежней калибровки FPR ≤ 5%. Пороги и параметры не подбираются по public или private. Целевой отчётный score — F1 из замороженного пакета `ar12-f1-v1`; гейты на него не влияют.

## Метрики

| Модель | Раздел | F1-score | TPR | FPR | Recall | Precision | p99, мс | Throughput, сообщений/с |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `matching` | public | 0.883271 | 0.840170 | 0.108108 | 0.840170 | 0.931034 | 0.108427 | 81077.02 |
| `matching` | private | 0.905501 | 0.875853 | 0.110256 | 0.875853 | 0.937226 | 0.108006 | 78225.54 |
| `boosting` | public | **0.952850** | 0.957567 | 0.090909 | 0.957567 | 0.948179 | 10.287588 | 141.25 |
| `boosting` | private | **0.952707** | 0.948158 | 0.079487 | 0.948158 | 0.957300 | 10.027139 | 131.97 |
| `transformer` | public | 0.933140 | 0.908062 | 0.066339 | 0.908062 | 0.959641 | 0.279502 | 4813.87 |
| `transformer` | private | 0.940684 | 0.919509 | 0.066667 | 0.919509 | 0.962857 | 0.268434 | 4943.40 |

## Диагностические гейты

| Модель | Раздел | FPR ≤ 0,05 | p99 ≤ 5 мс | Throughput ≥ 1 000 |
| --- | --- | --- | --- | --- |
| `matching` | public | нет | да | да |
| `matching` | private | нет | да | да |
| `boosting` | public | нет | нет | нет |
| `boosting` | private | нет | нет | нет |
| `transformer` | public | нет | да | да |
| `transformer` | private | нет | да | да |

## Измерение скорости и воспроизведение

Локальная CPU-оценка: модель загружается один раз, прогревается на первых 100 сообщениях раздела, затем каждое предсказание измеряется через `perf_counter_ns`. Загрузка модели не входит в p99/throughput. Это условия локального бенчмарка, а не одноразовые Docker-запуски Arena; квота CPU и фоновая нагрузка машины могут отличаться.

Прогон: `run-first-wha4_q9a`. Начало: `2026-11-20T16:23:43.812463+00:00`, конец: `2026-11-20T16:25:06.248926+00:00`. Общее время: **82.435 с**.

Исходные JSON, логи и копии моделей: [каталог прогона](../../../ways/baseline/.results/run-first-wha4_q9a). Хеши данных, кода, моделей и длительности: [manifest.json](../../../ways/baseline/.results/run-first-wha4_q9a/manifest.json). Каталог `.results` локальный и исключён из Git.

```bash
.venv/bin/python -m case.ways.baseline.retrain \
  --campaign case/campaign/ar-12-first --split public private \
  --report case/campaign/ar-12-first/artifacts/baseline-public-private-scores.md
```

Документ содержит private-метрики отдельного операторского сравнения; он не является обратной связью агентам завершённой кампании.
