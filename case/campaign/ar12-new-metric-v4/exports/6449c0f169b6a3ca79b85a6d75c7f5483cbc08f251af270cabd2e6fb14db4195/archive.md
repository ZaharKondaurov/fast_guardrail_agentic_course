# Артефакты кампании

Кампания: ar12-new-metric-v4. Финальный пакет: `6449c0f169b6a3ca79b85a6d75c7f5483cbc08f251af270cabd2e6fb14db4195`.

Доступ: operator_only. Private: complete.

- `board/rounds/`: планы, результаты раундов, ревью и заметки.
- `hypotheses.json`: все сохранённые гипотезы и изменения.
- `snapshots.zip`, `snapshot-index.json`: неизменяемые снимки всех предложений; ошибки подготовки явно отмечены в индексе.
- `finalists.json`, `finalists/`: точный финальный пакет и его исходники.
- `results/journal-export.json`: история предложений и измерений train/public.
- `lineage.svg`, `results/score-curves.json`: родословная и динамика score.
- `final-evaluation.json`, `operator/public/`: полные сохранённые агрегатные метрики для оператора; `operator/model-traces/`: исходные модельные запросы и ответы, если сохранены.

Рабочие копии снимков заменены архивом оригиналов. Сырые закрытые примеры, токены и несохранённые ответы моделей не входят в архив.
