# EXH winners vs losers, B28 + live, checked on the backtest (2026-12-29, research only, no bot change)
Pre-registration: reports/EXH_WL_RECENT_2026-12-29_PREREG.md. Every filter armed on 12-29 applied.

| | Trades | Wins | Average |
|---|---|---|---|
| B28 | 40 | 65 % | +1.69 |
| Live 12-22 → 12-29 | 11 | 45 % | −0.42 |
| Backtest 2020-09 → 2026-11 | 1,720 | 56 % | +1.20 |

- Live BANK 4 · −10.5 points in total; the other 7 trades 57 % · +0.85. 11 trades in a row at −0.42 or worse: 12.5 % of all stretches in 2025-26, 14.7 % over all years.
- Scan: 183 rebuilt variables, 17,896 cells (1D + every pair), plus 100 entry stamps, 5,044 cells. Best recent split: luck 0.90 (1D) and 0.68 (2D); stamps 0.13 and 0.61. The top 200 recent pairs: 24 % also worse in the backtest (49 % by luck). Joint score luck 0.52 / 0.60. Cells losing in both and in ≥ 2 of 3 periods: 7, against 7.5 by luck.
- Leads that vanish on the backtest: ETH up > 0.11 % in the last 5 min (recent 10 · 10 % · −4.13; backtest 238 · +1.28 vs +1.19), 15m RSI ≤ 62.85 (recent −0.93; backtest +1.55 vs +1.10), 3 h return ≤ 5.6 % (recent −2.45; backtest +1.44 vs +1.12), 1h ADX > 38 (recent −0.28; backtest +1.22 vs +1.18).
- Same sign everywhere: weekdays (B28 +0.77 vs +3.39, live −2.46 vs +5.02, backtest +1.04 vs +1.55). Weekdays still earn in the backtest: not a filter.
- Not testable: 114 stamps recorded on under 80 % of the trades (mostly other sleeves' own fields). Order book and tape at the entry were not re-read here (DL 771: nothing).
**Verdict: NO SEPARATOR, NO CHANGE.**

## Addendum 1 — signs that the buyers ran out (operator: focus on the theory of the trade)
12 pre-registered signs with natural lines (PREREG Addendum 1): push against push, pump VWAP, taker buying, open interest and small traders over the last push, target vs support.
- **Exhaustion score (share of signs present), prediction "higher is better":** backtest low 628 · +1.34 / middle 393 · +0.93 / high 699 · +1.23 (rank correlation −0.01); B28 +0.14 / −0.09 / +2.93; live −6.16 (1) / +5.96 (2) / −1.30 (8). FAIL.
- **Divergence:** B28 16 · 81 % · +3.76 vs 24 · 54 % · +0.30; backtest +1.39 vs +1.06 but reversed in 2020–23. Requiring it: account 2025-26 +2.76 → +2.37 %/day, 2023-25 +1.10 → +0.86.
- **No divergence + long top wick (≥ 50 %):** backtest 278 · 48 % · +0.28 vs +1.38, B28 8 · −1.34, live 3 · +2.51; luck 0.10; account +2.76 → +2.78 (max DD −53 → −56) and +1.10 → +1.05. The wick leg points against the theory. FAIL.
- **Open interest fell over the push ∧ target above its low:** backtest 49 · 43 % · −0.37, negative in all three periods; account +0.02 / +0.01; B28 4 · +0.44; live 0. Opposite to the predicted sign (new longs entering = better). Too small, FAIL.
Verdict: NO FILTER. Taker / open-interest data cover 48 % of 2020–23, 100 % after.
