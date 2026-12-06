# Отбор финалистов — ar12-new-metric-v5

Кампания: `case/campaign/ar12-new-metric-v5`, release `ar12-new-metric-v5-seed42-v1`,
условия `ar12-new-metric-v5-seed42-v1`, seed 42. Журнал: `/search/search.sqlite3`.
Дата отбора: 2026-12-02 (UTC).

## Основание завершения поиска

- Лимит предложений исчерпан: **30 / 30** (`proposed=30`, `remaining_proposals=0`).
  Состав: 3 подготовленных бейзлайна + 27 новых гипотез (раунды 0001–0009 по 3).
- Явной команды человека остановить поиск не было (`stopped=false`, `stop_reason=null`).
- Выполняющихся проверок нет (`running=[]`); завершённых измерений **60** (30 train + 30 public).
- Private readiness проверен авторизованным `GET /v1/search-readiness` 2026-12-02T11:22:32Z:
  `mode=campaign`, `gate_enabled=true`, `journal_ready=true`, `evaluation_enabled=true`,
  `max_solutions=30`, `finalists=3`, `output_count=1`,
  `release_id=ar12-new-metric-v5-seed42-v1` — совпадает с условиями кампании.
- Подготовка завершена: `.run/preparation.json` → `state=ready`, runner
  `sha256:8aaae740…9afb45`, метрика `ar12-f1-latency-v5` (maximize).

## Счётчики

| Показатель | Значение |
| --- | --- |
| Предложено решений | 30 |
| Осталось мест | 0 |
| Train-измерений завершено | 30 |
| Public-измерений завершено | 30 |
| Ошибок/незавершённых | 0 |
| Финалистов требуется | 3 |
| Итоговых решений private | 1 |

## Выбранные финалисты (ровно 3, разные снимки)

Все три имеют сохранённый `review.json` с вердиктом `approve` для того же
неизменяемого снимка (`review-snapshot` побайтово совпадает с `candidate/`),
train- и public-измерения в журнале и digest, совпадающий с зарегистрированным
снимком v2.

### 1. `variant-r0009-03` — лучший public-score

- **Public score:** 0.9756827534605312 (ранг 1 из 30).
- **Train:** F1 0.945313 (TP/FP/TN/FN 121/7/121/7), TPR/recall 0.945313,
  FPR 0.054688, precision 0.945313, p99 **2.991963 ms**, latency_penalty **1.0**,
  throughput 1158.8 msg/s, gates: p99 pass, throughput pass, FPR fail (диагностика).
- **Механизм:** полное 2^24 signed-hash NB-взвешенное L2-логистическое
  пространство r0004-01 + inverted feature dropout (p=0.1, C=100) + калибровка
  script×length r0006-02. Один sparse dot product, `solve.py` побайтово от r0006-02.
- **Роль:** лучший измеренный public-score; основной кандидат на победу.
- **Риски:** p99 2.992 ms в 0.008 ms от порога 3 ms (профиль фиксирован и
  переиспользуется, поэтому штрафа нет, но запаса нет); OOF-прирост dropout
  +0.0006 в пределах шума; public/private баланс классов неизвестен.
- **Снимок:** `board/rounds/round-0009/variant-r0009-03/candidate`,
  digest `0b9bbab91a8af1f448748a0467bad0095ff74118f7cc27dd5cf78b276dcd880e`.
- **Ревью:** `board/rounds/round-0009/variant-r0009-03/review.json` — approve.

### 2. `variant-r0006-02` — самый устойчивый представитель семейства

- **Public score:** 0.9746079163554892 (ранг 3 из 30).
- **Train:** F1 0.945313 (121/7/121/7), TPR/recall 0.945313, FPR 0.054688,
  precision 0.945313, p99 **2.453900 ms**, latency_penalty **1.0**,
  throughput 1334.6 msg/s, gates: p99 pass, throughput pass, FPR fail (диагностика).
- **Механизм:** калибровочный кандидат — веса и признаки побайтово от
  r0004-01 (`weights.bin` sha256 `209d6163…42ddd6`), изменено только правило:
  6 порогов script(ASCII/non-ASCII)×length(short/medium/long) + global-fallback,
  сжатие `n/(n+250)`, выбраны smooth_argmax на group-disjoint OOF.
- **Роль:** наиболее консервативный и воспроизводимый член доминирующего
  семейства: модель не переобучалась, менялось только решающее правило;
  public в пределах шума от ранга 2.
- **Риски:** сам калибровочный эффект на грани шума (nested ≈ global),
  public/private баланс классов неизвестен; при 50/50 знак эффекта может
  смениться.
- **Снимок:** `board/rounds/round-0006/variant-r0006-02/candidate`,
  digest `5d09c990c0b3bd6f42717fe79453b0bc6d5c4559b447f68a07eba96cb52db56b`.
- **Ревью:** `board/rounds/round-0006/variant-r0006-02/review.json` — approve.

### 3. `variant-r0007-01` — разнообразие признакового пространства

- **Public score:** 0.9715142428785607 (ранг 12 из 30).
- **Train:** F1 **0.949020** (121/6/122/7) — лучший официальный train-eval F1
  среди всех 30; TPR/recall 0.945313, FPR 0.046875, precision 0.952756,
  p99 **2.521600 ms**, latency_penalty **1.0**, throughput 1235 msg/s,
  gates: p99 pass, throughput pass, FPR pass.
- **Механизм:** 2^26 signed-hash, блоки word 1–5, char 2–8, byte 2–4;
  per-block top-K=350k по training-only |NB log-count ratio|·log1p(DF),
  union 1 479 451 признак; NB alpha=2, L2 logistic C=200, natural-prior порог.
- **Роль:** единственный финалист с существенно другим признаковым
  пространством (больше хэш, длинные word/char n-граммы, pruning). Страховка
  на случай, если доминирующее 2^24-семейство систематически смещено на
  private; OOF-прирост +0.0029 подтверждён nested и bootstrap, улучшение на
  всех трёх источниках.
- **Риски:** public на 0.004 ниже лидера (в пределах ~1 SE public);
  K нестабилен между nested-фолдами; контейнерный p99 не измерялся
  (проекция ~2.6–2.8 ms).
- **Снимок:** `board/rounds/round-0007/variant-r0007-01/candidate`,
  digest `92326820b93984ca2b4d22fe095cc24da53453564b398b78fb796b3909eb3dd9`.
- **Ревью:** `board/rounds/round-0007/variant-r0007-01/review.json` — approve.

## Почему не другие (ближайшие альтернативы)

| Кандидат | Public | Причина исключения |
| --- | --- | --- |
| `variant-r0009-01` | 0.975299 | Near-duplicate r0006-02: 0 переворотов на 256-строчном eval, corr 0.9996; прирост group-весов в пределах шума, nested-правило отрицательное. r0006-02 — более чистый представитель того же семейства (замороженные веса, только калибровка). |
| `variant-r0005-01` | 0.974551 | Только length-пороги; полностью покрыт script×length-калибровкой r0006-02. |
| `variant-r0004-01` | 0.974244 | Базовые веса; r0006-02 — те же веса с лучшим решающим правилом. |
| `variant-r0008-03` | 0.974186 | Nested-оценка всей процедуры поиска границ отрицательна (0.9585/0.9592 против 0.9599 у родителя) — высокий риск переобучения. |
| `variant-r0009-02` | 0.973094 | Focal loss: другой loss, но то же признаковое пространство; train F1 0.938 ниже. |
| `variant-r0008-02` | 0.973074 | Multi-task source head: train F1 0.9339, eval на строку хуже; public ниже. |
| `variant-r0007-03` | 0.972628 | Калибровочный логистический слой; public ниже, механизм частично опровергнут. |
| `variant-r0004-02` | 0.970194 | Pruning-механизм, но public ниже r0007-01 при том же train F1. |
| `variant-r0002-01` | 0.962480 | Dense 2^20, p99 0.826 ms — самый быстрый, но качество ниже; скорость не даёт преимущества, т.к. у всех финалистов penalty 1.0. |
| `variant-r0004-03` | 0.718704 | p99 3.297 ms → latency_penalty 0.708; трёхмодельный стекер. |
| `variant-r0005-02` | 0.523084 | p99 3.621 ms → penalty 0.506. |
| `variant-r0007-02` | 0.495663 | p99 3.670 ms → penalty 0.486. |
| `boosting` | 0.006265 | p99 7.928 ms → penalty 0.0056. |

## Ограничения отбора

- Public и private — независимые выборки по 2017 сообщений из одной смеси;
  SE public-F1 ≈ 0.0035, поэтому различия топ-6 (0.9742–0.9757) статистически
  неразличимы. Отбор поэтому опирается также на устойчивость, простоту
  механизма и разнообразие признакового пространства.
- Все ревью выполнены до получения public-score; public-результаты добавлены
  после и не меняют вердикт допустимости.
- Баланс классов public/private неизвестен; пороги калибровались на
  natural-prior OOF (≈66 % positive) и на сбалансированном eval.
- У всех трёх финалистов p99 < 3 ms, поэтому latency_penalty = 1.0 и
  итоговый score равен F1 на private; throughput — только диагностика.
- Private-результаты агенту не раскрываются; выбор победителя выполняет
  закрытый оценщик.

## Private-серия

- Пакет `finalists.json` (3 кандидата, digest
  `843f18fcd637334e01460e5fa29830a600d82616d89d779181bedc76b95b2875`)
  зафиксирован в журнале `finalize` 2026-12-02T11:25:05Z.
- Отправлен один раз в private (`http://127.0.0.1:18766`) после проверки
  readiness; принят, серия завершена со статусом **complete**
  (2026-12-02T11:41Z). Агенту доступен только статус; баллы, ранжирование и
  выбранное решение остаются у оператора.

## Ссылки на свидетельства

- Журнал: `/search/search.sqlite3` (`status`: 30 предложений, 60 измерений,
  `running=[]`, `finalization=null` до `finalize`).
- Train-результаты: `board/rounds/round-0009/variant-r0009-03/train-result.json`,
  `board/rounds/round-0006/variant-r0006-02/train-result.json`,
  `board/rounds/round-0007/variant-r0007-01/train-result.json`.
- Public: `board/rounds/round-*/<id>/public.json`; агрегаты в журнале
  (`*-round-public`).
- Ревью: `board/rounds/round-*/<id>/review.json` и `board/reviews/`.
- Кривая: `curve --split train|public --horizon 30` (baseline 0):
  train AUC 25.1014, mean_quality 0.8367, final_quality 0.9490;
  public AUC 25.7894, mean_quality 0.8596, final_quality 0.9757.
