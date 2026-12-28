# Edge per live sleeve and "should DIST be disabled?" (2026-12-28)
Plan: EDGE_AND_SIZE_2026-12-28_PREREG.md (+ Addendum 1). Scripts: scripts/EDGE_AND_SIZE_2026-12-28_{1..5}.py. Research only, no bot change. Filters were chosen on this data: every average is an upper estimate.
## Edge, today's rules, 2023-07 -> 2026-11 (90 % interval from resampled weeks)
| Sleeve | Trades | Wins | Average | 90 % | P(<= 0) | Without the best 5 |
|---|---|---|---|---|---|---|
| DIST | 1,296 | 45 % | +1.20 | +0.88 / +1.53 | 0.000 | +1.17 |
| EXH | 1,529 | 56 % | +1.14 | +0.92 / +1.37 | 0.000 | +1.13 |
| ENCORE | 135 | 38 % | +11.40 | +6.35 / +17.15 | 0.000 | +5.21 (best 5 = 56 % of the gain) |
| HT (from 2025-02) | 264 | 45 % | +0.40 | -0.15 / +0.93 | 0.12 | +0.29 |
| WILLY (from 2025-01) | 510 | 62 % | +0.00 | -0.27 / +0.29 | 0.50 | -0.22 |
WILLY by half-year: -0.19 / -0.53 / -0.16 / +1.02. HT: -0.26 / +1.39 / -0.39 / +0.53.
B28 as traded -> on today's rules: HT 43 · +0.44 -> 30 · +2.30 · EXH 79 · -0.13 -> 48 · +1.16 · ENCORE 7 · -2.74 -> 5 · +10.92 · WILLY 12 · +2.22 -> 6 · +5.45 · DIST 35 · -0.50 -> 25 · +2.05 (sum 176 · -0.01 -> 114 · +2.31). Live 24 · +0.52 as traded.
## DIST on / off
| Whole account | 2025-02 -> 2026-11 | 2023-07 -> 2025-02 |
|---|---|---|
| With DIST | 2,689 · +2.70 / -57 / -23 | 833 · +1.02 / -34 / -30 |
| Without DIST | 1,843 · +2.04 / -39 / -21 | 560 · +0.64 / -37 / -20 |
DIST is positive in all 7 half-years (+0.65 to +2.54) and 67 % of weeks. After the 15 % week: next 26 trades 62 % · +3.36, next 60 42 % · +0.38.
Pause after a bad stretch (last 10 closed <= 20 % wins): the next trades 113 · 48 % · +1.66 vs 1,188 · 45 % · +1.18; account +2.69 / -47 and +0.88 / -37. 20 trades <= 15 %: 11 · -0.39 (one stretch only). Not supported.
## Sizes (measured before the operator dropped the topic)
If the true averages are half of the backtest's, today's sizes give about +0.96 %/day with a typical one-year fall of 72 % (x 0.5: +0.65 and 44 %). Past-only sizing: +2.61 / -55 vs fixed +3.08 / -59. Linear daily approximation, checked against the real book (+2.67 vs +2.70).
## Addendum 2: DIST / EXH off only in a bull market
| Bull = BTC daily EMA50 > EMA200 | Trades in a bull | Outside |
|---|---|---|
| DIST 2023-25 | 328 · 45 % · +1.38 | 1 trade |
| DIST 2025-26 | 539 · 42 % · +0.77 (513 · +1.00 without 1-8 Oct) | 428 · 48 % · +1.62 |
| EXH 2021-23 | 178 · 51 % · +0.77 | 147 · 42 % · +0.13 |
| EXH 2023-25 | 522 · 52 % · +1.01 | 2 trades |
| EXH 2025-26 | 527 · 56 % · +0.97 | 478 · 61 % · +1.48 |
| Whole account | 2025-02 -> 2026-11 | 2023-07 -> 2025-02 |
|---|---|---|
| Today | 2,689 · +2.70 / -57 | 833 · +1.02 / -34 |
| DIST off in a bull | 2,221 · +2.48 / -45 | 561 · +0.64 / -37 |
| EXH off in a bull | 2,235 · +2.32 / -56 | 370 · +0.53 / -29 |
| Both off in a bull | 1,708 · +2.00 / -49 | 45 · +0.13 / -29 |
Three other definitions (200-day average; trend + 30 days up; trend + within 10 % of the 90-day high) agree: both sleeves positive in the bull in every period, the account earns less. DL 859's narrow rally: DIST off +2.71 / -45 and +0.92 / -28; EXH off +2.71 / -58 and +0.97 / -26. BTC data starts 2021-01, so 2021 before 20 July is not tested. Verdict: not supported.
## Addendum 3: BTC at new all-time highs
| New high within 3 days, run | BTC | DIST | EXH |
|---|---|---|---|
| 2024-03-05 -> 03-17 | -3 % | 14 · +0.74 | 26 · +0.73 |
| 2024-11-06 -> 12-20 | +28 % | 45 · +0.85 | 54 · +1.80 |
| 2025-05-21 -> 05-25 | -2 % | 5 · +4.02 | 0 |
| 2025-07-09 -> 07-17 | +6 % | 24 · +2.58 | 24 · +1.02 |
| 2025-08-13 -> 08-16 | -5 % | 11 · +4.42 | 6 · +3.10 |
| 2025-10-05 -> 10-09 | -3 % | 17 · 18 % · -3.63 | 11 · -0.07 |
| All | | 116 · 43 % · +1.01 | 121 · 56 % · +1.31 |
Off only then: DIST +2.67 / -45 / -23 and +1.02 / -26 / -20 · EXH +2.69 / -57 / -23 and +0.94 / -27 / -23 · both +2.63 / -45 / -23 and +0.91 / -26 / -15 (today +2.70 / -57 / -23 and +1.02 / -34 / -30). Trades 2,639 / 786 · 2,655 / 766 · 2,598 / 708 (2,689 / 833). New high within 7 / 14 days, within 2 / 5 % of the high and new high + 5 % in 7 days: same reading. The skipped trades earn, so the pre-set condition fails. DIST off is close to a free insurance on the past data (fall smaller in both periods, return about equal), but its 2025-26 part is one week. B28 / live: BTC never closer than -48.6 % to its high, 0 trades.
