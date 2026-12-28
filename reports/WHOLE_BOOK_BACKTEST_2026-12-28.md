# Whole account backtest, five live sleeves on today's rules (2026-12-28)
Plan: WHOLE_BOOK_BACKTEST_2026-12-28_PREREG.md. Scripts: scripts/WHOLE_BOOK_BACKTEST_2026-12-28_{build,book}.py. Research only, no bot change. Replaces DL 784's combined book (+2.41 %/day, max DD -64 %, older rules).
Rules: 2025-02-03 -> 2026-11-13, one compounding balance, today's sizes, 4 positions, one per coin, funding and fees in.
| | Trades | WR | Avg | %/day | Max DD | Worst day |
|---|---|---|---|---|---|---|
| Whole account | 2,689 | 52 % | +1.31 | +2.70 | -57 | -23 |
| 2025-H1 | 363 | 49 % | +0.62 | +0.55 | -44 | -20 |
| 2025-H2 | 910 | 50 % | +1.09 | +2.75 | -57 | -22 |
| 2026-H1 | 683 | 50 % | +1.11 | +1.61 | -45 | -23 |
| 2026-H2 (to 11-13) | 733 | 57 % | +2.11 | +6.48 | -34 | -20 |
| 2023-07 -> 2025-02 without HT (almost no WILLY) | 833 | 50 % | +1.33 | +1.02 | -34 | -30 |
4.1 trades/day; 0.5 positions open on average; 9 signals lost to the 4-slot limit, 141 to one per coin; 19 of 22 calendar months positive (worst 2025-03 -27 %); 41 % of days negative, 40 of 649 days <= -10 %; longest time under water 66 days.
| Sleeve | Trades in the book | WR | Avg | Alone %/day, DD | Account without it %/day, DD |
|---|---|---|---|---|---|
| EXH | 935 | 58 % | +1.20 | +1.06, -39 | +1.82, -56 |
| ENCORE | 102 | 35 % | +13.31 | +0.91, -27 | +1.84, -58 |
| DIST | 901 | 44 % | +1.07 | +0.89, -50 | +2.04, -39 |
| HT | 253 | 43 % | +0.27 | +0.11, -65 | +2.63, -60 |
| WILLY | 498 | 62 % | +0.03 | -0.02, -74 | +2.71, -57 |
Daily results of the sleeves are uncorrelated (all |r| <= 0.08). The -57 % (2025-09-20 -> 10-08): DIST 37 trades, -57 points of the account (simple sum); EXH -9, ENCORE -7, WILLY -4, HT 0.
| What if | %/day | Max DD | Worst day |
|---|---|---|---|
| All sizes x 0.75 | +2.14 | -46 | -18 |
| All sizes x 0.5 | +1.51 | -33 | -12 |
| ENCORE 0.75 (before DL 853) | +2.98 | -59 | -23 |
| HT 10x | +2.68 | -58 | -24 |
| ENCORE lock +15 -> +5 (DL 855) | +2.72 | -57 | -23 |
| Every sleeve's average cut 30 % (filters were chosen on this data) | +1.65 | -71 | -24 |
| ... cut 50 % | +0.95 | -82 | -26 |
| 0.10 % more cost per trade | +2.39 | -60 | -23 |
| Without the 10 best trades | +1.81 | -57 | -23 |
Resampled 10-day blocks (3,000): %/day 1.9 - 3.5, max DD -39 to -70 (median -54), P(max DD worse than -50 %) 70 %. Any 30 days in a row: 12 % lose money, p5 -17 %.
Limits: realised results only (open losses not marked, so the true fall is a little deeper); filters fitted on these trades; EXH's second universe (WIDE), manual trades and capacity limits absent, so the compounded total is meaningless and is not quoted; HT's exit minutes re-derived from 1m bars; WILLY = its 12-10 today-rules file.
