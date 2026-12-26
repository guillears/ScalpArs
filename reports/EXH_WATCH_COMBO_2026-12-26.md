# EXH deep dive: every watch item, their pairs, all variables with extreme cuts (2026-12-26, research only)
Pre-registration: EXH_WATCH_COMBO_2026-12-26_PREREG.md. Size X 0.609, today's filters (incl. DL 832), TP 6. %/day over every calendar day.
Base: backtest 2024-06 → 2026-11 1,220 · 57 % · +1.15 · +0.875 %/d · DD −36.8 | older years 2020-09 → 2024-05 790 · 47 % · +0.48 · +0.134 · DD −44.8 | B28 50 · 62 % · +1.31 · +1.136 · DD −16.5 | live 4 · 50 % · +0.80 · +0.348 · DD −2.7.

## 1. Squeeze filter (= EXH_SQUEEZE_RISING, cuts frozen 11-30, DL 674): settled funding ≤ −1.5 % ∧ OI ÷ volume ≤ 0.075 ∧ coin up in the last hour
| | blocked | rest | %/day | max DD |
|---|---|---|---|---|
| backtest | 18 · 28 % · −3.14 | +1.21 | 0.875 → 0.914 | same |
| older years | 9 · 22 % · −2.69 | +0.51 | 0.134 → 0.144 | same |
| B28 | 2 · 100 % · +4.91 | +1.16 | 1.136 → 0.962 | same |
| live | 0 | +0.80 | same | same |
- 23 coins; worst coin 17 % of the backtest loss. Dose: funding ≤ −1.25 −1.63 · −1.5 −3.14 · −1.75 −4.31 · −2 −4.69; every neighbour negative in the older years. Falling coin instead of rising: +1.22 (17), so all three legs matter.
- Luck p 0.002 inside the 34 items / pairs, OPTIMISTIC: the cell was first found in data 2023-07 → 2026-11. Older years: 7 of the 9 were already in that data; the 2 never-used trades both lost.
- Fails the pre-registered N ≥ 15 on the older years (9). Rare (about 7 a year), so the gain is small.

## 2. BTC bounce (post-hoc, from B28): BTC ≤ −15 % under its 30-day high ∧ BTC 5m EMA20 rising ∧ coin EMA5-8 gap ≤ 0.1 %
B28 20 · 40 % · −1.05 (rest +2.89), 1.136 → 1.565, DD −16.5 → −7.0. Backtest 43 · +0.13, 0.875 → 0.872. Older 20 · −0.40, 0.134 → 0.138. Live blocks its TOWNS winner, 0.348 → −0.363.
Backtest + older p 0.13, and it REVERSES at today's depth: BTC ≤ −20 % 29 · +0.86; ≤ −25 % 14 · +2.55. Not a filter.
B28 stored stamps: best separator BTC distance to its 30-day high (p 0.007, 102 variables): > −27.1 % 17 · 88 % · +4.35 vs 33 · 48 % · −0.25. Backtest at the same cut 13 · +0.61 below it (rest +1.16); older 11 · +1.62. = EXH_BTC_DD30 (watch).

## 3. Everything else
- BTC ≤ −30 %: B28 24 · +0.13, block 1.136 → 1.117, DD −16.5 → −7.7; backtest has 0 such trades, older 5 · +3.75.
- Exhaustive with extreme cuts: 46 variables 169,663 cells (worst p 0.08) + 16 5-minute coin / BTC variables 153,035 cells (worst p 0.20). Losing backtest cells also losing in the older years: 28.7 % vs 29.4 % by luck. The best cells pass luck in the backtest but do not hold in the older years (e.g. +3.82 → +0.50).
- Multipliers × 1.5: no group beats luck in the watch family. Every one raises %/day because it adds size (all trades × 1.5: 0.875 → 1.254, DD −36.8 → −50.9).
- Not covered: EXH_TOPPOS_CUT (order-flow data since 11-19 only), 31 % of older-year trades without open interest, book / tape. Exits not re-run (closed, DL 753; TP 6 vs 7 and TP 5 stay on their watch lines).
