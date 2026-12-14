# THEORY6 ⑥ — EXH same-window stop clustering + entry-rate limit + size by edge (2026-12-14)

Pre-registered: reports/THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md §2 ⑥ (frozen, nothing re-fit). Research only — no bot change. Script: scripts/THEORY6_EXH_SIZE_2026-12-14.py.

Cohorts: **batch B30** = EXHAUSTION_SHORT fills 11-18 → 12-14 kept on today's stack (B30_TODAY_STACK flags; 13 B29-filter fills out), REAL booked P&L and real close time — IN-SAMPLE (the give-back observation came from B30). **Backtest** = 1,672 EXH kept on today's stack, today's exit (TP min(20×ATR, 7) / SL min(1.5×ATR, 6) / 24 h), 2024-06 → 2026-11. One size X = 0.5 × 0.24375 × 5 = 0.609 per fill, DCR over every UTC calendar day by exit day; max DD on the daily equity path; worst day = worst daily return.

Caveat (batch): only TAKEN fills exist — a signal the bot never took (slots, guards) is invisible, so the rule's batch read can only remove fills, never show replacements; it is a lower-bound read. In the backtest every kept fill is a signal, but the backtest has no shared-book limit either.

## 1 · Batch B30 (real fills, in-sample)

53 fills · WR 55 % · Σ +48.2 % at 1× · 24 stops. Last week 12-08 → 12-14: 12 fills · WR 42 % · Σ -11.2 % · 7 stops in 6 hour windows.

**Batch B30 — stops per UTC-hour window** (24 stops in 23 windows; 53 kept fills)

| stops in the window | windows | stops | share of stops | stop $ at today's size (% of account) |
|---|---|---|---|---|
| 1 | 22 | 22 | 92 % | -78.5 % |
| 2 | 1 | 2 | 8 % | -6.8 % |

Worst 5 windows at today's size (X = 0.609): 2026-12-12 14h 2 stops -6.8 % · 2026-11-21 11h 1 stops -4.5 % · 2026-12-09 09h 1 stops -4.5 % · 2026-11-28 08h 1 stops -4.2 % · 2026-12-11 12h 1 stops -3.9 %

Losses in windows with ≥ 3 stops: 0 windows, +0.0 % of -140.1 % gross 1× loss (= -0 %); at today's size +0.0 % of the account. Windows with ≥ 2 stops carry 8 % of the gross loss.
Same-UTC-day stops: max 3 · days with ≥ 3 stops 1 of 15 stop-days; entry hours with ≥ 3 entries: 1.

**Batch B30 — at most 2 new entries per rolling 60 min:** skips 1 of 53 fills (0 stops · 1 winners) in 1 entry-hour windows; skipped Σ +6.9 % at 1× (avg +6.95 %, WR 100 %)

| period | fills before → after | DCR %/day before → after | max DD % | worst day % | pass (DD ↑ ∧ worst ↑ ∧ DCR ≥) |
|---|---|---|---|---|---|
| all | 53 → 52 | +0.970 → +0.810 | -15.6 → -15.6 | -10.2 → -10.2 | ❌ |

**Batch B30 (sensitivity) — at most 3 new entries per rolling 60 min:** skips 0 of 53 fills (0 stops · 0 winners) in 0 entry-hour windows; skipped Σ +0.0 % at 1× (avg +0.00 %, WR 0 %)

| period | fills before → after | DCR %/day before → after | max DD % | worst day % | pass (DD ↑ ∧ worst ↑ ∧ DCR ≥) |
|---|---|---|---|---|---|
| all | 53 → 53 | +0.970 → +0.970 | -15.6 → -15.6 | -10.2 → -10.2 | ❌ |

## 2 · Backtest (1,672 kept, today's exit)


**Backtest — stops per UTC-hour window** (799 stops in 762 windows; 1672 kept fills)

| stops in the window | windows | stops | share of stops | stop $ at today's size (% of account) |
|---|---|---|---|---|
| 1 | 729 | 729 | 91 % | -2191.8 % |
| 2 | 29 | 58 | 7 % | -175.8 % |
| 3 | 4 | 12 | 2 % | -41.6 % |

Worst 5 windows at today's size (X = 0.609): 2025-05-30 12h 3 stops -11.3 % · 2024-11-24 08h 3 stops -10.5 % · 2026-08-20 17h 3 stops -10.3 % · 2024-11-16 19h 3 stops -9.5 % · 2026-09-17 15h 2 stops -7.5 %

Losses in windows with ≥ 3 stops: 4 windows, -68.2 % of -3964.2 % gross 1× loss (= 2 %); at today's size -41.6 % of the account. Windows with ≥ 2 stops carry 9 % of the gross loss.
Same-UTC-day stops: max 10 · days with ≥ 3 stops 96 of 414 stop-days; entry hours with ≥ 3 entries: 6.

**Backtest — at most 2 new entries per rolling 60 min:** skips 12 of 1672 fills (7 stops · 5 winners) in 11 entry-hour windows; skipped Σ -1.3 % at 1× (avg -0.11 %, WR 42 %)

| period | fills before → after | DCR %/day before → after | max DD % | worst day % | pass (DD ↑ ∧ worst ↑ ∧ DCR ≥) |
|---|---|---|---|---|---|
| all | 1672 → 1660 | +1.180 → +1.182 | -42.3 → -42.3 | -23.3 → -23.3 | ❌ |
| 2024-H1 | 17 → 17 | +0.642 → +0.642 | -5.8 → -5.8 | -4.6 → -4.6 | ❌ |
| 2024-H2 | 224 → 220 | +0.905 → +0.895 | -23.3 → -23.3 | -23.3 → -23.3 | ❌ |
| 2025-H1 | 212 → 212 | +0.335 → +0.335 | -42.3 → -42.3 | -17.6 → -17.6 | ❌ |
| 2025-H2 | 476 → 472 | +1.403 → +1.433 | -36.8 → -36.8 | -21.8 → -21.8 | ❌ |
| 2026-H1 | 315 → 314 | +1.250 → +1.267 | -19.4 → -19.4 | -12.1 → -12.1 | ❌ |
| 2026-H2 | 428 → 425 | +2.381 → +2.349 | -36.9 → -36.9 | -17.8 → -17.8 | ❌ |

Half-years passing: **0 / 6** (bar ≥ 4 / 6) → FAIL

**Backtest (sensitivity) — at most 3 new entries per rolling 60 min:** skips 2 of 1672 fills (1 stops · 1 winners) in 2 entry-hour windows; skipped Σ +0.7 % at 1× (avg +0.37 %, WR 50 %)

| period | fills before → after | DCR %/day before → after | max DD % | worst day % | pass (DD ↑ ∧ worst ↑ ∧ DCR ≥) |
|---|---|---|---|---|---|
| all | 1672 → 1670 | +1.180 → +1.179 | -42.3 → -42.3 | -23.3 → -23.3 | ❌ |
| 2024-H1 | 17 → 17 | +0.642 → +0.642 | -5.8 → -5.8 | -4.6 → -4.6 | ❌ |
| 2024-H2 | 224 → 222 | +0.905 → +0.902 | -23.3 → -23.3 | -23.3 → -23.3 | ❌ |
| 2025-H1 | 212 → 212 | +0.335 → +0.335 | -42.3 → -42.3 | -17.6 → -17.6 | ❌ |
| 2025-H2 | 476 → 476 | +1.403 → +1.403 | -36.8 → -36.8 | -21.8 → -21.8 | ❌ |
| 2026-H1 | 315 → 315 | +1.250 → +1.250 | -19.4 → -19.4 | -12.1 → -12.1 | ❌ |
| 2026-H2 | 428 → 428 | +2.381 → +2.381 | -36.9 → -36.9 | -17.8 → -17.8 | ❌ |

Half-years passing: **0 / 6** (bar ≥ 4 / 6) → FAIL

## 3 · Size by edge (DL 547 — information, no pass bar)

Kelly X = exposure (notional ÷ account) maximising log growth for a binary bet of +avg win / −avg loss per fill: X* = p ÷ avg loss − (1 − p) ÷ avg win (as fractions). Floor = one-sided 95 % Wilson lower bound of WR. Breakeven WR = |avg loss| ÷ (avg win + |avg loss|). Per-fill Kelly assumes independent bets — EXH stops cluster, so the daily-series Kelly (same-day fills summed) is shown beside it.

| cohort | N | WR obs | WR floor (1-sided 95 % Wilson) | breakeven WR | avg win % | avg loss % | avg % | Kelly X at obs | Kelly X at floor | ½-Kelly at floor | today X | today ÷ ½-Kelly-floor | per-stop cost today (% acct) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| backtest | 1672 | 51.8 % | 49.8 % | 41.9 % | +6.82 | -4.92 | +1.16 | 3.47 | 2.76 | 1.38 | 0.609 | 0.44× | 3.0 % |
| batch B30 | 53 | 54.7 % | 43.5 % | 47.3 % | +6.49 | -5.84 | +0.91 | 2.40 | -1.25 | -0.62 | 0.609 | floor Kelly ≤ 0 | 3.6 % |
| batch last week 12-08 → 12-14 | 12 | 41.7 % | 22.0 % | 49.1 % | +6.32 | -6.11 | -0.93 | -2.41 | -8.73 | -4.37 | 0.609 | floor Kelly ≤ 0 | 3.7 % |

| cohort | calendar days | growth-optimal X on the DAILY 1× series (clustering-aware) | ½ of it | max same-hour stops × today's per-stop cost |
|---|---|---|---|---|
| backtest | 898 | 2.25 | 1.13 | 3 × 3.0 = 9.0 % |
| batch B30 | 27 | 2.56 | 1.28 | 2 × 3.6 = 7.1 % |

### Size grid (DCR / max DD / worst day)

**Backtest** — one size for every fill, every calendar day 2024-06-02 → 2026-11-16

| size | X | DCR %/day | max DD % | worst day % | worst hour-window % |
|---|---|---|---|---|---|
| 0.25 × today | 0.152 | +0.321 | -12.2 | -5.8 | -2.8 |
| 0.50 × today | 0.305 | +0.625 | -23.3 | -11.6 | -5.7 |
| 0.75 × today | 0.457 | +0.911 | -33.3 | -17.5 | -8.5 |
| 1.00 × today | 0.609 | +1.180 | -42.3 | -23.3 | -11.3 |

**Batch B30 (real, in-sample)** — one size for every fill, every calendar day 2026-11-18 → 2026-12-14

| size | X | DCR %/day | max DD % | worst day % | worst hour-window % |
|---|---|---|---|---|---|
| 0.25 × today | 0.152 | +0.264 | -4.0 | -2.5 | -1.7 |
| 0.50 × today | 0.305 | +0.514 | -7.9 | -5.1 | -3.4 |
| 0.75 × today | 0.457 | +0.749 | -11.8 | -7.6 | -5.1 |
| 1.00 × today | 0.609 | +0.970 | -15.6 | -10.2 | -6.8 |

### Where the bad days come from (information — NOT a tested window; a day-window rule would be a new pre-registration)

| cohort | worst 5 days at today's size | stops that day | distinct stop hours | fills that day |
|---|---|---|---|---|
| backtest | 2024-11-16 -23.3 % | 10 | 7 | 12 |
| backtest | 2025-11-22 -21.8 % | 7 | 6 | 8 |
| backtest | 2025-11-17 -18.6 % | 8 | 6 | 10 |
| backtest | 2026-09-25 -17.8 % | 7 | 7 | 8 |
| backtest | 2025-04-21 -17.6 % | 7 | 5 | 8 |
| batch B30 | 2026-12-12 -10.2 % | 3 | 2 | 3 |
| batch B30 | 2026-11-25 -7.4 % | 2 | 2 | 2 |
| batch B30 | 2026-11-27 -6.2 % | 2 | 2 | 2 |
| batch B30 | 2026-12-07 -5.1 % | 2 | 2 | 2 |
| batch B30 | 2026-11-21 -4.3 % | 2 | 2 | 3 |

## 4 · Verdict

- **Entry-rate limit 2 / 60 min: FAIL** — backtest half-years passing 0 / 6 (bar ≥ 4 / 6); sensitivity 3 / 60 min 0 / 6. The rule barely binds (backtest skips 12 of 1,672 fills; batch skips 1 of 53, a TP winner) and leaves every max DD and worst day unchanged. Same-HOUR stop clustering is rare: 91 % of backtest stops are alone in their hour, max 3; batch max 2. The theory's mechanism (one bounce stops several shorts in the same hour) is not where EXH's bad days come from — they are spread over several hours of one day (table above).
- **Size by edge (information):** backtest WR 51.8 % · floor 49.8 % vs breakeven 41.9 % → per-fill ½-Kelly at floor X = 1.38; daily-series (clustering-aware) ½-Kelly ≈ 1.13; today X = 0.609 sits below both. At the 53-fill batch the floor (43.5 %) is BELOW its breakeven (47.3 %) → Kelly at floor ≤ 0 (the batch alone does not prove an edge at 95 %); last week 12 fills 42 % WR, Σ −11.2 %. Per-stop cost today ≈ 3.0 % (backtest avg stop) – 3.7 % (last week) of the account.
- **Size grid:** DCR, max DD and worst day scale ~linearly with size (no compounding cliff yet): today = +1.18 %/day, max DD −42 %, worst day −23 % on the backtest; ½ today = +0.63 %/day, −23 %, −12 %. The trade-off is pure risk appetite — no size choice is decided here (operator).
- Research only, no bot change. Batch numbers are in-sample (B30 motivated ⑥).
