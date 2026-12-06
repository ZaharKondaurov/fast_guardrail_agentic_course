# Архитектурные решения AR-12

Актуальное совместное описание архитектуры — [ADR-0007](0007-current_campaign_runtime.md), сверенное с кодом и последней кампанией `ar12-new-metric-v5` на 2026-12-03. Ранние ADR описывают последовательные решения; их версии метрик и числа относятся к своему этапу.

- [ADR-0001](0001-first_launch.md): первый запуск.
- [ADR-0002](0002-f1_deduplicated_campaign.md): F1 и дедупликация.
- [ADR-0003](0003-grouped_latency_resumable_campaigns.md): группы, три источника, latency-score, раунды, изоляция и seeded-восстановление; исходный протокол v2.
- [ADR-0004](0004-train_performance_profile.md): один профиль 5+100 на train, v3.
- [ADR-0005](0005-persistent_candidate_sessions.md): один контейнер на split, v4.
- [ADR-0006](0006-three_ms_latency_budget.md): порог 3 мс, v5.
- [ADR-0007](0007-current_campaign_runtime.md): текущая архитектура, read-only-ревью, трейсы, reasoning и техническое восстановление.

Замороженные условия и архивы предыдущих кампаний сохраняются. Для конкретного результата источником служат её `runtime.json`, lock-файлы, пакет `metric/`, журнал и manifest операторского архива.
