# Бейзлайны на разбиении ar-12-first: public, private

Это отдельный операторский эксперимент. Исходные алгоритмы `case/ways/baseline/{matching,boosting,transformer}` переобучены на выбранном train в изолированных копиях. Существующие модели и завершённые кампании не перезаписывались.

## Данные и условия

- **train:** 11420 примеров; `/home/zakhar/Homework/AITH/fast_guardrail_agentic_course/case/campaign/ar-12-first/.run/data/train.jsonl`.
- **public:** 1114 примеров; `/home/zakhar/Homework/AITH/fast_guardrail_agentic_course/case/dataset/ar12-deduplicated-v2/ar12.public.jsonl`.
- **private:** 1123 примеров; `/home/zakhar/Homework/AITH/fast_guardrail_agentic_course/case/dataset/ar12-deduplicated-v2/ar12.private.jsonl`.

Seed — 42. Обучение и калибровка используют только выбранный train. Matching использует весь train. Boosting и Transformer выделяют внутренние 20% train для калибровки FPR ≤ 5%. Оценочные разделы не используются для подбора порогов или параметров. Метрика — `ar12-f1-v1`.

Историческая метрика: score = F1, гейты диагностические.


## Метрики

| Модель | Раздел | Score | F1-score | TPR | FPR | Recall | Precision | p99, мс | Throughput, сообщений/с |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `matching` | public | 0.883271 | 0.883271 | 0.840170 | 0.108108 | 0.840170 | 0.931034 | 0.086877 | 89026.69 |
| `matching` | private | 0.905501 | 0.905501 | 0.875853 | 0.110256 | 0.875853 | 0.937226 | 0.081643 | 101965.12 |
| `boosting` | public | 0.940256 | 0.940256 | 0.934936 | 0.093366 | 0.934936 | 0.945637 | 3.098658 | 354.02 |
| `boosting` | private | 0.944253 | 0.944253 | 0.935880 | 0.087179 | 0.935880 | 0.952778 | 3.557726 | 351.72 |
| `transformer` | public | 0.926007 | 0.926007 | 0.893918 | 0.063882 | 0.893918 | 0.960486 | 0.172488 | 5979.74 |
| `transformer` | private | 0.937544 | 0.937544 | 0.911323 | 0.061538 | 0.911323 | 0.965318 | 0.170377 | 6020.55 |

## Диагностические гейты

| Модель | Раздел | FPR ≤ 0,05 | p99 ≤ 5 мс | Throughput ≥ 1 000 |
| --- | --- | --- | --- | --- |
| `matching` | public | нет | да | да |
| `matching` | private | нет | да | да |
| `boosting` | public | нет | да | нет |
| `boosting` | private | нет | да | нет |
| `transformer` | public | нет | да | да |
| `transformer` | private | нет | да | да |

## Измерение скорости и воспроизведение

Local CPU; load once, warm up on first 100 examples, then time each prediction. No Docker.

Прогон: `run-ar-12-first-p8tv6dmm`. Начало: `2026-12-01T08:45:13.528946+00:00`, конец: `2026-12-01T08:46:21.026411+00:00`. Общее время: **67.497 с**.

Исходные JSON, логи и копии моделей: [каталог прогона](../../../ways/baseline/.results/run-ar-12-first-p8tv6dmm). Хеши данных, кода, моделей и длительности: [manifest.json](../../../ways/baseline/.results/run-ar-12-first-p8tv6dmm/manifest.json). Каталог `.results` локальный и исключён из Git.

```bash
.venv/bin/python -m case.ways.baseline.retrain --campaign /home/zakhar/Homework/AITH/fast_guardrail_agentic_course/case/campaign/ar-12-first --metric-dir /home/zakhar/Homework/AITH/fast_guardrail_agentic_course/case/campaign/ar-12-first/metric --candidate matching boosting transformer --split public private --report /home/zakhar/Homework/AITH/fast_guardrail_agentic_course/case/campaign/ar-12-first/artifacts/baseline-public-private-scores.md
```

Документ содержит private-метрики отдельного операторского сравнения.
