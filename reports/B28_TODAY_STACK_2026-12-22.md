# B28 per sleeve on today's filters, exits and sizes — PAPER 2026-11-18 → 12-22 (35 calendar days)

Script scripts/build_b28_today_stack.py · per-fill file B28_TODAY_STACK_CF.csv · export BASELINE28_batch1118-1222_orders.csv (205 closed, 0 open).
In-sample: most of today's rules were chosen on these fills. Slots, exchange brackets and the shared balance are not re-simulated.

| sleeve | size | as traded N · WR · avg % · $ | today: kept N | WR | avg % | avg without best | %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|---|---|
| FRENZY_WILLY_HT | 0.75 × 8× | 43 · 47% · +0.44 · +1,021 | 30 | 63% | +2.30 | +2.17 | +2.67 | -6.0 | -6.0 |
| FRENZY_WILLY | 0.75 × 5× | 12 · 83% · +2.22 · +620 | 6 | 100% | +5.45 | +2.40 | +0.80 | 0.0 | 0.0 |
| EXHAUSTION_SHORT | 0.5 × 5× | 79 · 46% · -0.13 · -444 | 63 | 60% | +1.13 | +1.05 | +1.15 | -21.9 | -10.2 |
| DISTRIBUTION_SHORT | 0.5 × 5× | 35 · 37% · -0.50 · -841 | 29 | 41% | +0.67 | +0.34 | +0.26 | -17.0 | -7.5 |
| ENCORE_LONG | 0.75 × 5× | 7 · 43% · -2.74 · -440 | 5 | 60% | +9.17 | -1.20 | +0.93 | -14.2 | -9.3 |
| **TOTAL (sleeves on today)** | — | 176 · 47% · -0.01 · -84 | 133 | 59% | +1.79 | +1.42 | +5.89 | -11.3 | -11.3 |
| FLATBASE_SHORT (off) | 0.2 × 1× | 21 · 38% · -4.17 · -3,505 | 20 | 50% | -2.61 | -3.02 | -0.07 | -2.5 | -1.1 |
| NOSPOT_SHORT (off) | 0.2 × 5× | 8 · 12% · -3.85 · -1,005 | 8 | 12% | -3.85 | -5.39 | -0.22 | -7.3 | -2.2 |

Total account: × 7.42 over the 35 days. As traded, all sleeves: 205 fills · 44% · avg -0.59 % · $-4,594.
Without the best trade (ENCORE_LONG RIVERUSDT 12-02, +50.6 %): +4.72 %/day. Funding added to the re-priced EXH / DIST / ENCORE fills: DISTRIBUTION_SHORT -2.6 pts · ENCORE_LONG +0.0 pts · EXHAUSTION_SHORT -15.4 pts.
Still open on today's DIST exit (24 h not over): MIRAUSDT +5.37 % (Exit B, OPEN at 12-22 15:30, marked to market).
