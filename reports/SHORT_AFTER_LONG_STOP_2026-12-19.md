# Short after a same-coin long stop — RESULTS (2026-12-19)

Pre-registration: `reports/SHORT_AFTER_LONG_STOP_2026-12-19_PREREG.md` (written before any outcome, unchanged). Code: `scripts/SHORT_AFTER_LONG_STOP_2026-12-19.py`. Net % per fill (fees, slippage, funding as the loaders book them).

Trigger longs: HT today's stack 363 + WILLY 545 replay fills, window = their common span 2025-02-03 → 2026-11-17; lost = net < 0 (48 %).

## EXH backtest (today's stack) — 1387 fills in the trigger window (262 outside it dropped)

| cell | N | WR | avg % | Σ % | days |
|---|---|---|---|---|---|
| all | 1387 | 52 % | +1.17 | +1625.6 | 473 |
| P1 | 34 | 59 % | +1.51 | +51.4 | 33 |
| S1 | 28 | 61 % | +1.70 | +47.6 | 27 |
| C_win | 72 | 43 % | +0.06 | +4.1 | 64 |
| C_any | 106 | 48 % | +0.52 | +55.6 | 96 |
| rest (not P1) | 1353 | 52 % | +1.16 | +1574.2 | 468 |

**P1:** N 34 on 33 days · WR 59 % vs breakeven 42 % · 95 % upper bound +3.15 · top day 8 % / top pair 15 % of the loss · 2025: +1.11 vs rest +0.94 (N 23) · 2026: +2.35 vs rest +1.36 (N 11) · luck p 0.633 · C_win avg +0.06 vs rest +1.16 → **FAIL** (legs ✗✗✓✓✗✗✗)

**S1:** N 28 on 27 days · WR 61 % vs breakeven 42 % · 95 % upper bound +3.53 · top day 10 % / top pair 10 % of the loss · 2025: +1.87 vs rest +0.91 (N 19) · 2026: +1.33 vs rest +1.38 (N 9) · luck p 0.695 · C_win avg +0.06 vs rest +1.16 → **FAIL** (legs ✗✗✓✓✗✗✗)

## DIST backtest (today's stack) — 1097 fills in the trigger window (396 outside it dropped)

| cell | N | WR | avg % | Σ % | days |
|---|---|---|---|---|---|
| all | 1097 | 43 % | +0.91 | +1002.6 | 478 |
| P1 | 31 | 45 % | +1.45 | +45.0 | 30 |
| S1 | 31 | 45 % | +1.45 | +45.0 | 30 |
| C_win | 49 | 39 % | +0.02 | +1.0 | 43 |
| C_any | 80 | 41 % | +0.58 | +46.0 | 71 |
| rest (not P1) | 1066 | 43 % | +0.90 | +957.6 | 472 |

**P1:** N 31 on 30 days · WR 45 % vs breakeven 36 % · 95 % upper bound +3.59 · top day 7 % / top pair 7 % of the loss · 2025: -0.15 vs rest +0.76 (N 15) · 2026: +2.95 vs rest +1.06 (N 16) · luck p 0.673 · C_win avg +0.02 vs rest +0.90 → **FAIL** (legs ✗✗✓✓✗✗✓)

**S1:** N 31 on 30 days · WR 45 % vs breakeven 36 % · 95 % upper bound +3.61 · top day 7 % / top pair 7 % of the loss · 2025: -0.15 vs rest +0.76 (N 15) · 2026: +2.95 vs rest +1.06 (N 16) · luck p 0.661 · C_win avg +0.02 vs rest +0.90 → **FAIL** (legs ✗✗✓✓✗✗✓)

## Real fills — current batch 11-18 → 12-19 on TODAY's filters (in-sample: the lead came from here; never counted)

| sleeve | cell | N | WR | avg % | Σ % | days |
|---|---|---|---|---|---|---|
| DISTRIBUTION_SHORT | P1 | 0 | – | – | – | – |
| DISTRIBUTION_SHORT | C_win | 2 | 100 % | +9.93 | +19.9 | 2 |
| DISTRIBUTION_SHORT | rest (not P1) | 27 | 37 % | +0.20 | +5.5 | 21 |
| EXHAUSTION_SHORT | P1 | 1 | 0 % | -4.44 | -4.4 | 1 |
| EXHAUSTION_SHORT | C_win | 2 | 50 % | +0.36 | +0.7 | 2 |
| EXHAUSTION_SHORT | rest (not P1) | 59 | 56 % | +1.28 | +75.4 | 26 |

## Verdict

- EXH P1: **FAIL**
- EXH S1: **FAIL**
- DIST P1: **FAIL**
- DIST S1: **FAIL**

## Input checks
- EXH backtest 1,387 + 262 outside the window = 1,649 (= DL 769's today's-stack count).
- DIST 1,097 + 396 = 1,493 (= DL 728).
- Deep-review fixes (re-run, no verdict change): the window is the triggers' COMMON span as pre-registered (the first run used their union, 2025-01-13 → 2026-12-14); the luck test matches the half-year mix (first run: calendar year); the trigger window is (close, close + 3 h] as written.
- HT triggers = the G-363 today's-stack cohort.
- DIST S1 = P1 exactly: every DIST short in P1 opened ≤ 1 h after the losing long.

## What it means
- **The theory is refuted on the backtest.** Shorts opened right after a same-coin long LOST did as well as or slightly better than other shorts:
  - EXH P1: 34 · 59 % · +1.51 vs rest +1.16.
  - DIST P1: 31 · 45 % · +1.45 vs rest +0.90.
  - Both sleeves are testable (≥ 15 fills on ≥ 8 days), and both fail every outcome leg. Random draws of the same size look this bad 63–70 % of the time.
- **On today's filters the batch lead itself shrinks to one fill.** Of the 4 batch shorts that followed a losing long (INIT, ZK, ENSO, YB), only INIT survives today's filters: ZK, ENSO and YB had their short or their long blocked. The "4 / 4 losers" was mostly fills today's stack no longer takes.
- **The control went the other way (information only, post-hoc, not a candidate).** Shorts after a same-coin long that WON were weaker:
  - EXH 72 · 43 % · +0.06.
  - DIST 49 · 39 % · +0.02.
  
  Their average is still ≥ 0, so they are not a filter candidate on the locked bar. Promoting a reversed-sign control after the fact would be refitting.

## Verdict
**FAIL — NO CHANGE, no observe line.** Re-open only on ≥ 8 new real P1 matches on today's filters that average below the rest.

## Addendum 1 (operator, after the results: "what about this? … we dont want a breakeven bot") — C_win as a REMOVAL case

Post-hoc: C_win was a control, its weakness was seen in the results. Read here as a block (removal) under the breakeven-cohort rule, never armed from this read. Same frozen definition: short ≤ 3 h after a same-coin long that WON, with no losing long in the window.

### EXH backtest (2025-02-03 → 2026-11-16, size X 0.61)

| | N | WR | avg % | Σ % | %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|
| before | 1387 | 52 % | +1.17 | +1625.6 | +1.366 | -41.3 % | -21.9 % |
| blocked (C_win) | 72 | 43 % | +0.06 | +4.1 | | | |
| after | 1315 | 53 % | +1.23 | +1621.5 | +1.367 | -50.5 % | -21.9 % |

Per half-year (blocked vs rest): 2025-H1: +2.08 (N 10) vs rest +0.55 · 2025-H2: -1.18 (N 18) vs rest +1.16 · 2026-H1: -0.13 (N 15) vs rest +1.43 · 2026-H2: +0.22 (N 29) vs rest +1.48

Blocked cell: breakeven WR 42 % · day-clustered 95 % upper bound +1.08 · avg 90 % range -1.06 … +1.21 · luck p 0.049 (random same-size set this weak) · 64 days · top pair 6 % of the loss · exits: 29 TP / 41 stop / 2 other · leave-best-out avg -0.04

### DIST backtest (2025-02-05 → 2026-11-17, size X 0.61)

| | N | WR | avg % | Σ % | %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|
| before | 1097 | 43 % | +0.91 | +1002.6 | +0.781 | -53.0 % | -18.8 % |
| blocked (C_win) | 49 | 39 % | +0.02 | +1.0 | | | |
| after | 1048 | 43 % | +0.96 | +1001.6 | +0.782 | -53.0 % | -18.8 % |

Per half-year (blocked vs rest): 2025-H1: +4.93 (N 6) vs rest +0.45 · 2025-H2: -1.22 (N 21) vs rest +0.88 · 2026-H1: +1.01 (N 14) vs rest +0.69 · 2026-H2: -2.12 (N 8) vs rest +1.75

Blocked cell: breakeven WR 36 % · day-clustered 95 % upper bound +1.68 · avg 90 % range -1.71 … +1.83 · luck p 0.195 (random same-size set this weak) · 43 days · top pair 7 % of the loss · exits: 17 TP / 30 stop / 2 other · leave-best-out avg -0.18

### Current batch 11-18 → 12-19 on TODAY's filters (size X 0.61; in-sample)

| sleeve | before N · WR · avg · Σ | blocked N · avg · Σ (pairs) | after N · WR · avg · Σ | %/day before → after |
|---|---|---|---|---|
| DISTRIBUTION_SHORT | 27 · 37 % · +0.20 · +5.5 | 2 · +9.93 · +19.9 (ROBO, CYBER) | 25 · 32 % · -0.57 · -14.4 | +0.019 → -0.354 |
| EXHAUSTION_SHORT | 60 · 55 % · +1.18 · +71.0 | 2 · +0.36 · +0.7 (VANA, ROBO) | 58 · 55 % · +1.21 · +70.3 | +1.255 → +1.246 |

**Addendum 1 verdict: NOT a removal case — NO CHANGE, no observe line.**
- Blocking C_win leaves %/day unchanged in the backtest: EXH +1.366 → +1.367, DIST +0.781 → +0.782.
- Max drawdown gets worse for EXH (−41.3 → −50.5 %) and is unchanged for DIST. Worst day is unchanged in both.
- Across half-years: EXH's cell is weaker than the rest in 3 of 4 (better only in 2025-H1), DIST's in 2 of 4 — EXH is consistently weak, but removing it still adds nothing to %/day and deepens max DD.
- EXH luck p 0.049 is post-hoc, from a 4-cell family with a reversed-sign read, so it does not survive.
- In the batch (today's filters) the block would have cut DIST's two +9.9 winners (ROBO, CYBER): DIST +0.02 → −0.35 %/day.
