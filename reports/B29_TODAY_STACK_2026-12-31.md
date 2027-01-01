# B29 (LIVE 2026-12-22 → 12-31) and B28 (PAPER 2026-11-18 → 12-22) on today's filters, exits and sizes

Script scripts/build_b29_today_stack.py · per-fill files B28_ / B29_TODAY_STACK_CF.csv · changes TODAY_RULES_2026-12-31.csv.
Cells: trades · win rate · average per trade · compound per calendar day · max drawdown · worst day, all at today's sizes. Bot trades only.
In-sample: most of the rules shipped in December were chosen on these trades. Expect less from new trades.

## B29

| sleeve | as traded (at today's size) | today's filters and exits |
|---|---|---|
| HT | 9 · 56% · +1.72 % · +1.90 %/day · DD -16 · worst day -6 | 8 · 62% · +2.44 % · +2.53 %/day · DD -11 · worst day -6 |
| WILLY | 2 · 100% · +1.04 % · +0.19 %/day · DD 0 · worst day 0 | 2 · 100% · +1.04 % · +0.19 %/day · DD 0 · worst day 0 |
| EXH | 18 · 44% · -0.72 % · -0.90 %/day · DD -14 · worst day -6 | 16 · 50% · -0.11 % · -0.22 %/day · DD -14 · worst day -6 |
| DIST | 9 · 56% · +1.41 % · +0.68 %/day · DD -6 · worst day -3 | 7 · 86% · +4.88 % · +2.01 %/day · DD -1 · worst day -1 |
| ENCORE | 1 · 0% · -10.20 % · -0.64 %/day · DD -6 · worst day -6 | 1 · 0% · -10.20 % · -0.64 %/day · DD -6 · worst day -6 |
| **Total** | 39 · 51% · +0.18 % · +0.93 %/day · DD -35 · worst day -15 | 34 · 62% · +1.29 % · +3.58 %/day · DD -28 · worst day -11 |

Without the best trade (HT SKYAIUSDT +6.0 %): 33 · 61% · +1.15 % · +2.85 %/day · DD -28 · worst day -11.
Blocked by today's filters: DIST_FLAT_BTC 2 (booked avg -4.07 %) · EXH_OLD_TOP 2 (booked avg -5.64 %) · WILLY_HT_FLAT_QUIET 1 (booked avg -4.05 %).

## B28

| sleeve | as traded (at today's size) | today's filters and exits |
|---|---|---|
| HT | 43 · 47% · +0.44 % · +0.50 %/day · DD -36 · worst day -23 | 26 · 69% · +2.89 % · +2.94 %/day · DD -6 · worst day -6 |
| WILLY | 12 · 83% · +2.22 % · +0.64 %/day · DD -6 · worst day -6 | 6 · 100% · +5.45 % · +0.80 %/day · DD 0 · worst day 0 |
| EXH | 79 · 46% · -0.13 % · -0.35 %/day · DD -31 · worst day -14 | 40 · 65% · +1.68 % · +1.11 %/day · DD -11 · worst day -8 |
| DIST | 35 · 37% · -0.50 % · -0.39 %/day · DD -18 · worst day -9 | 25 · 52% · +2.05 % · +0.83 %/day · DD -13 · worst day -6 |
| ENCORE | 7 · 43% · -2.74 % · -0.36 %/day · DD -17 · worst day -7 | 5 · 80% · +10.94 % · +0.83 %/day · DD -6 · worst day -6 |
| **Total** | 176 · 47% · -0.01 % · +0.10 %/day · DD -47 · worst day -23 | 102 · 66% · +2.75 % · +6.59 %/day · DD -11 · worst day -11 |

Without the best trade (ENCORE RIVERUSDT +50.6 %): 101 · 65% · +2.28 % · +5.75 %/day · DD -11 · worst day -11.
Blocked by today's filters: DIST_FLAT_BTC 2 (booked avg -5.07 %) · DIST_FLOOR_ROOM 1 (booked avg -6.32 %) · DIST_HOT_SMALL 1 (booked avg -6.26 %) · DIST_REENTRY_WHILE_OPEN 2 (booked avg +0.02 %) · E2 2 (booked avg -5.10 %) · EXH_OLD_TOP 13 (booked avg +0.97 %) · EXH_REVERSAL 8 (booked avg -0.25 %) · EXH_SQUEEZE 2 (booked avg -1.26 %) · MARKET_CRASH 2 (booked avg -10.18 %) · PAIR_HELD_BY_DIST 1 (booked avg +4.01 %) · PREMIUM_GAP 2 (booked avg -3.86 %) · TODAY_FILTERS_B28/CRASH 17 (booked avg -2.97 %) · TODAY_FILTERS_B29 17 (booked avg -4.89 %) · WILLY_HT_FLAT_QUIET 4 (booked avg +0.32 %).
