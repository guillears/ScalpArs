# B29 — coin-level separators INSIDE the BTC bear-crash state (FLATBASE_SHORT · DISTRIBUTION_SHORT): PRE-REGISTRATION

Written 2026-12-11 BEFORE any outcome of this study was read. Research only, no bot / config change.

Operator (12-11): "this is not a good filter! to block everything, winners and losers! there is something you must be missing, a 2D or
something — something of market + pair?"

## Cell (fixed, not re-fitted)
Crash cell = entry day's BTC state paused in `reports/B29_SHORT_CRASH_PAUSE_2026-12-11_data/btc_state_daily.csv` (BTC 1d EMA50 < EMA200 ∧
close ≤ −20 % below its 30-day high — the engine's `services/market_crash` leg ③ + `services/distribution.btc_dd30`).
- FB: `backtest_extended.csv` mode TODAY (expected ≈ 67 crash fills of 610). DIST: `selected_rows.csv` kept (≈ 53 of 1,533).
- Real: FB batch 20 (`cohort.csv` src == batch), DIST 17 (`kept_fills_summary.csv`) — all inside the cell.
- Episodes = paused-day runs merged over gaps ≤ 3 days (7 since 2025-11).

## Theory: why a SHORT fails inside a BTC crash, coin by coin
In a crash the short's edge comes from the coin following BTC lower. It fails when (i) the coin is decoupled from BTC's downside (it has
its own bid), (ii) its downside is already spent so it bounces hardest on relief rallies, (iii) it is the high-beta name squeezed when
BTC bounces, (iv) shorts are crowded (negative funding with OI rising = fuel for a squeeze), (v) it is thin (a small bid moves it).

Each variable is computed at entry from CLOSED 1h bars before the entry (coin and BTC futures klines, one code path for backtest and
real fills); crowding legs from the aligned daily-metrics read (OI, rows ≤ T − 5 min) and the stamped funding (backtest) / the engine
stamp or the B29_DIST_3D rebuild (real).

| # | hypothesis (zone = predicted LOSER) | variable | zone side |
|---|---|---|---|
| H1a | held up vs BTC, 24 h | rs24 = coin ret 24 h − BTC ret 24 h | high |
| H1b | held up vs BTC, 7 d | rs7d | high |
| H1c | held up vs BTC, 30 d | rs30d | high |
| H2a | already crashed more than BTC | ddx = coin drawdown from its 30-day high − BTC's (pts) | low (fell more) |
| H2b | sitting near its 30-day low | pos30 = (close − low30) / (high30 − low30) | low |
| H3a | squeezed on BTC relief bars, 1 h | beta_up1h = OLS slope of coin on BTC 1 h returns over 7 d, BTC-up bars only | high |
| H3b | same, 4 h bars | beta_up4h (4 h bars, 14 d, BTC-up bars) | high |
| H3c | does not follow BTC down | beta_dn1h (7 d, BTC-down bars) | low |
| H4 | crowded shorts | funding < 0 ∧ OI 24 h change > 0 (FB) / OI 4 h change > 0 (DIST, its stamped horizon) | the conjunction |
| H5 | thin coin | vol24 = 24 h quote volume (USD) from 1 h klines | low |
| H6 | idiosyncratic coin | corr7d = coin–BTC 1 h return correlation over 7 d | low |
| H7 | relief rally already under way on the coin | bounce7d = close / 7-day low − 1 | high |

**Cuts.** Continuous variables: the median of the sleeve's NON-crash fills (outcome-blind; values written by the `quant` stage into the
addendum below before `run`). Theory cuts, read beside it (same direction): rs = 0 (H1), beta_up = 1 (H3a/b), corr = 0.5 (H6).
H4 is a sign rule (no cut).

## Reads (per sleeve)
1. Crash cell, backtest: zone vs rest — N · WR · avg, Δ avg with a 90 % day-block bootstrap CI, distinct days per side.
2. Real batch fills: same cut, direction agreement, N per side.
3. Outside the crash (non-crash fills): same cut → interaction (crash-specific) vs a general effect.
4. Exploratory (flagged): every coin variable (1D, at non-crash median and terciles) and every pair of variables, incl. BTC market
   variables at the coin × market cross (2D quadrants at non-crash medians), inside the crash cell; statistic = count of cells with
   |Welch t| ≥ 2 and ≥ 8 fills per side, plus the max |t|; null = 1,000 day-block circular shifts of the outcome (time-ordered, shift at
   a day boundary). Power: with ~35 crash days and fill SD ≈ 5–7 %, only Δ ≳ 4–5 pts of avg is detectable.
5. Survivors only: the locked expectancy bar on the blocked crash-zone cohort (WR < breakeven; avg < 0 at 95 % by a day-clustered
   bootstrap; ≥ 8 distinct days, no day / pair ≥ 50 % of the loss; N ≥ 15), DCR one size before → after (backtest crash days, all
   days, this batch), per-episode signs, LOO, 30–50 % haircut, and what it cuts from the pre-batch crash winners.

A pass needs: predicted direction in the backtest crash cell AND in the real batch, AND crash-specific or not refuted outside, AND the
bar. Anything else = observe line or nothing. Never re-fit a cut on the crash-cell outcomes.

## Addendum (written by the `quant` stage, outcome-blind)

Frozen cuts (non-crash medians), written 2026-12-11 16:51 UTC by `quant`, before `run`:

| variable | FB cut | DIST cut | theory cut |
|---|---|---|---|
| rs24 (H1a held up vs BTC 24 h, zone high) | 12.19 | 23.74 | 0.0 |
| rs7d (H1b held up vs BTC 7 d, zone high) | 17.61 | 26.38 | 0.0 |
| rs30d (H1c held up vs BTC 30 d, zone high) | 7.573 | 20.13 | 0.0 |
| ddx (H2a crashed more than BTC, zone low) | -13.54 | -1.267 |  |
| pos30 (H2b near its 30-day low, zone low) | 0.5427 | 0.8559 |  |
| beta_up1h (H3a squeezed on BTC up bars (1 h), zone high) | 0.8466 | 0.9005 | 1.0 |
| beta_up4h (H3b squeezed on BTC up bars (4 h), zone high) | 0.8773 | 0.8621 | 1.0 |
| beta_dn1h (H3c does not follow BTC down, zone low) | 1.33 | 1.354 |  |
| vol24 (H5 thin coin, zone low) | 1.274e+08 | 3.715e+07 |  |
| corr7d (H6 idiosyncratic coin, zone low) | 0.2232 | 0.3068 | 0.5 |
| bounce7d (H7 relief rally on the coin, zone high) | 29.57 | 43.09 |  |
| H4 crowding | funding < 0 ∧ OI change > 0 | same | sign rule |
