# DIST while BTC makes new highs (2026-12-28)
Plan: DIST_BTC_NEW_HIGHS_2026-12-28_PREREG.md. Scripts: scripts/DIST_BTC_NEW_HIGHS_2026-12-28_{states,episodes,random,size}.py. Today's rules, research only.
**States tested:** BTC within 1 / 2 / 3 / 5 % of its 30 / 90 / 180 / 365-day high and all-time high, alone and with BTC 7 d >= 3 / 5 %, and "a new high made in the last 3 / 7 days": 55 cells. Outside 2025-09-20 -> 10-08 every cell is positive (+0.94 to +2.46 per trade); the closer to the all-time high, the better (within 1 / 2 / 3 / 5 %: +2.38 / +1.94 / +1.62 / +1.70 vs +1.2 to +1.3). RSI-refused signals: no loss either (within 5 %: 432 · +0.37 vs -0.05).
| BTC within 5 % of its all-time high | DIST | EXH | Whole account, %/day, max DD |
|---|---|---|---|
| 2024-03-04 -> 04-12 | 23 · 35 % · -0.11 | 37 · +1.07 | +0.60, -26 (no HT / WILLY) |
| 2024-05-20 -> 06-07 | 4 · +0.34 | 3 · -0.31 | +1.43, -8 (no HT / WILLY) |
| 2024-10-29 -> 12-18 | 65 · 40 % · +1.32 | 110 · +1.36 | +1.83, -34 (no HT / WILLY) |
| 2025-01-17 -> 01-31 | 4 · +6.32 | 3 · +5.53 | +0.40, -18 (no HT) |
| 2025-05-10 -> 08-17 | 127 · 49 % · +2.06 | 107 · +1.28 | +2.23, -30 |
| 2025-10-01 -> 10-10 | 26 · 19 % · -3.38 | 20 · -0.40 | -2.78, -54 |
| All | 249 · 43 % · +1.14 (rest 1,052 · 46 % · +1.24) | | near the high 65 days +2.33, other days +2.74 (2025-26) |
**Whole account, skip DIST when BTC is within 5 % of its all-time high and up >= 3 % in 7 days:** 2025-26 81 signals skipped (+0.61 avg): 2,689 -> 2,619 trades, +2.70 -> +2.68 %/day, max DD -57 -> -45. 2023-07 -> 2025-02 81 skipped (+0.89): 833 -> 770, +1.02 -> +1.02, -34 -> -26. The state shifted in time at random (400): a fall as small in 5.8 % / 0.8 % of cases, both 0 of 400.
**But** it rests on two events: 2025-10-01 -> 10-10 (without it the 2025-26 result is +2.59 / -57, worse than today) and 2024-11-16 (7 DIST stops in one day). The skipped trades make money.
**B28 / live:** 0 trades in this state (BTC 61 % under its all-time high on 12-27), so the rule changes nothing now.
**Verdict:** fails the pre-registered bar (the trades do not lose outside the window). A risk-reduction case, not a loser filter; not urgent.
