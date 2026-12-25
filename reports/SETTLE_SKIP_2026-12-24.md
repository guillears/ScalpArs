# DIST / EXH shorts: close just before a large funding charge and reopen after it — FAIL, no change (2026-12-24)
Plan: reports/SETTLE_SKIP_2026-12-24_PREREG.md · code: scripts/SETTLE_SKIP_2026-12-24.py (build / report / real).

**Cohort:** today's signals, filters and exits, 1m candles, real funding, one position per coin: DIST 1,468 + EXH 1,173 fills; 313 settlements paying ≥ 0.25 % on 194 days (163 ≥ 0.5 %, 64 ≥ 1 %). Real: 118 closed fills since 11-18, 45 such settlements in 21 fills on 16 days (the open BABY short included).

**Mechanism — the price falls by the charge (ex-dividend):**
| Charge | events | average charge | price fall, 1 min before → 1 min after | → 5 min after | → 15 min after |
|---|---|---|---|---|---|
| none / received | 1,302 | 0.00 | +0.03 | +0.08 | +0.11 |
| 0.25 – 0.5 % | 150 | 0.36 | +0.40 | +0.37 | +0.31 |
| 0.5 – 1 % | 99 | 0.72 | +0.66 | +0.96 | +0.78 |
| ≥ 1 % | 64 | 1.45 | +1.36 | +2.08 | +2.32 |
| **all ≥ 0.25 %** | 313 | 0.70 | **+0.68** | +0.91 | +0.87 |
| **real fills ≥ 0.25 %** | 45 | 0.71 | **+0.70** | +0.79 | +0.69 |

**Gain per event at 0.30 % cost (backtest; real beside it):**
| Charge ≥ | reopen +1 min | +5 min | +15 min | real +1 min |
|---|---|---|---|---|
| 0.25 % | 38 % · −0.29 | 35 % · −0.52 | 41 % · −0.48 | 45 · 33 % · −0.31 |
| **0.50 % (primary)** | **44 % · −0.24** | 29 % · −0.71 | 37 % · −0.69 | 29 · 31 % · −0.41 |
| 1.00 % | 42 % · −0.23 | 25 % · −0.95 | 30 % · −1.18 | 7 · 29 % · −0.87 |

All 9 cells < 0 before 2026, in 2026, on EXH, on DIST, and at 0.15 % cost. Even free of cost the primary cell gains only +0.06. Every pass rule fails.
**%/day at 0.5 × 5× (primary cell):** DIST +0.566 → +0.554 · EXH +0.587 → +0.580 · both +1.137 → +1.118; max DD −57.9 → −58.1 %, worst day the same.
**BABY 12-24:** charge 0.94 %; the price fell 1.9 % across the stamp: −1.26 % reopening after 1 min, −0.40 after 5, +0.27 after 15.
**Reading:** funding is paid back by the fall that follows it. A short that steps out skips the charge and the fall, and pays two orders.
**Limits:** 1m opens, not ticks; the last estimate of the rate is taken as the settled one (favours the idea); same coins repeat (day blocks used); DIST floor target computed from 1m candles. An early run read a running-total funding file as rates; fixed before any gain was computed.
