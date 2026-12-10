# HT W/L — backtest proposes, real fills decide · PRE-REGISTRATION (2026-12-10)

Written after step 0 (backtest-vs-real gap, no feature read) and after the feature parity pass (no outcome used), BEFORE any stage-1
result. Script: scripts/HT_WL_BT2REAL_2026-12-10.py (`--stage search` reads the `- FEAT` lines below verbatim).

## Already seen (in-sample knowledge, stated up front)
- Step 0 outcome tables (BT by quarter, same-window twins). HT_BREADTH / HT_BEAR2D 12-10 already read `bear`, `brsi`, `drsi`, `acorr`,
  `rs`, `own_corr` as 1D / 2D cuts on both sets (refuted). HT_TP6_WL 11-18, HT_FILTER_BT 11-26, HT good-coin 12-01 (253 cells, 0 pass)
  read pair-level stamps on the real fills. A re-find of those is not new evidence.

## Cohorts
- SEARCH = backtest crash-kept fills opened in 2025 · HOLDOUT = backtest crash-kept fills opened in 2026 (to 11-17) ·
  DECIDE = real crash-kept fills (master B25–B27 13 + B28 19 + post 1 = 33; unscored fills are left out of a cell, never "rest").
- Outcome = net % at today's exit (+6 / −4 / 24 h; BT priced on the 1m path, real re-priced by the B28 machinery). Label check: 5m path
  "+6 before −4" agrees with net ≥ 5.5 on 99 % (BT) / 98 % (real), so ranking uses net %, WR uses net > 0.

## Features (33; parity class: P = rebuilt vs the bot's stamp passes corr ≥ 0.95 or same-side ≥ 90 % at the BT median;
## R = no same-definition stamp, identical code on identical 5m klines in both sets; M = market-wide → read in DAY units)
- FEAT `k_rsi` P — 5m RSI14 (corr 0.993)
- FEAT `k_adx` P — 5m ADX14 (0.995)
- FEAT `k_atr` P — 5m ATR14 % (1.000)
- FEAT `k_gap13_50` P — EMA13 vs EMA50 % (0.998)
- FEAT `k_dist13` P — close vs EMA13 % (0.997)
- FEAT `k_qv24_log` P — log10 24 h quote volume (1.000)
- FEAT `k_bar_ret` P — last closed bar return % (1.000)
- FEAT `f_rate` P — funding rate % (0.89, same side 92 %)
- FEAT `w_dip` P — WILLY spike-high dip % (audit rebuild vs stamp 0.985, N 6)
- FEAT `w_prevol` P — WILLY pre-volume 15 vs 60 min (1.000, N 6)
- FEAT `k_ret1h` R — coin return 1 h %
- FEAT `k_ret4h` R — coin return 4 h %
- FEAT `k_ret24h` R — coin return 24 h %
- FEAT `k_dip6h` R — close vs the 6 h max high %
- FEAT `k_hi_age_h` R — hours since the 6 h max high
- FEAT `k_run24` R — 6 h max high vs 24 h low % (pump size)
- FEAT `k_vwap24` R — close vs 24 h VWAP %
- FEAT `k_prevol1h` R — last-hour quote volume vs the 24 h hourly mean
- FEAT `k_qv24_vs7d` R — 24 h quote volume vs the prior 7-day daily mean
- FEAT `rs` R — coin return vs BTC, 60 min % (HT_BEAR2D rebuild)
- FEAT `own_corr` R — coin's own 24 h 5m correlation with BTC (HT_BEAR2D rebuild)
- FEAT `b_off24h` P M — BTC vs 24 h high % (0.999)
- FEAT `b_off30d` P M — BTC vs 30 d high % (1.000)
- FEAT `b_atr` P M — BTC 5m ATR % (1.000)
- FEAT `b_rsi1h` P M — BTC 1 h RSI14 (0.905, same side 95 %)
- FEAT `bear` P M — breadth bear % (0.984 / 97 %, HT_BREADTH)
- FEAT `brsi` P M — BTC 5m RSI14 (0.987, HT_BEAR2D)
- FEAT `drsi` P M — BTC 5m RSI change over 30 min (sign 100 %)
- FEAT `acorr` P M — entry_alt_corr24 (0.996, master N 13)
- FEAT `b_ret1h` R M — BTC return 1 h %
- FEAT `b_ret4h` R M — BTC return 4 h %
- FEAT `b_ret24h` R M — BTC return 24 h % (the stamp entry_btc_1d_ret_pct is a different definition, corr 0.75)
- FEAT `dbear` R M — breadth change over 30 min (HT_BEAR2D rebuild)

Dropped (blind spots): `hours` since spike (BT rebuild vs real stamp, parity never tested → `k_hi_age_h` stands in) · `cloc` (no
overlap to test) · spike-anchored VWAP (`entry_frenzy_vs_vwap_pct`: the audit's REAL rows do not carry it) · market cap, vol / mcap,
CMC rank, pair age, alpha tag, alt beta (no history for the BT) · order book / depth / OI / liquidations (no BT) · stamped run %
(different definition from `k_run24`).

## Stage 1 — SEARCH (BT 2025)
- Cuts frozen on BT 2025: terciles t1 / t2 and median. 1D zones: ≤ t1, > t2, ≤ median, > median. 2D: every feature pair, 4 quadrants at
  the medians. Cells = 33 × 4 + 528 × 4 = 2,244.
- Effect = zone avg − rest avg (net %). Rank statistic = day-clustered (UTC day) t of that difference.
- Eligible: zone N ≥ 20, rest N ≥ 20, zone ≥ 10 days, zone N ≥ 5 in each 2025 half and the effect the SAME SIGN in both halves.
- Family-wise null: net shuffled across the 2025 fills (1,000×), the whole search re-run, statistic = max |t| over eligible cells;
  p = share ≥ the observed max. A per-cell adjusted p = share of null maxima ≥ the cell's |t|.
- Shortlist ≤ 10: eligible cells by |t|, skipping a cell whose fill set overlaps a higher-ranked same-sign cell by Jaccard > 0.6.

## Stage 2 — HOLDOUT (BT 2026)
Same cell, same cut: zone − rest must have the same sign as in 2025, else DROPPED.

## Stage 3 — DECIDE (real fills)
Same sign on the real fills. Ship read only if the real zone is N ≥ 15 on ≥ 8 days; else "real too thin".

## Bars (step 4)
- BLOCK cell (effect < 0): locked expectancy bar on the zone — WR < HT breakeven 40 %, P(avg < 0) ≥ 0.95 by UTC-day bootstrap, ≥ 8 days,
  no single day / pair ≥ 50 % of the zone loss, N ≥ 15 — on the real zone AND the BT zone. A blocked cohort that is net positive on the
  real fills is never blocked.
- KEEP / size-up cell (effect > 0): Pattern-W on the zone — N ≥ 30, WR ≥ 70 %, avg ≥ +0.10 %, Σ > 0 (real AND BT zone).
- Survivors (holdout ∧ real same sign) get before → after at one size (HT 0.75 × 0.24375 × 5): DCR-cal %/day, max DD, worst day — BT all,
  BT 2026, master, B28 + post; LOO range; per-day / per-pair concentration; 30–50 % haircut on any Δ.

## Verdict rule (frozen)
- SHIP CANDIDATE: family-wise p < 0.05 AND all three stages AND real ship-N AND the bar. (Even then: operator decides; observe-first rule.)
- OBSERVE LINE (frozen cut, read at batch reviews): holdout ∧ real same sign, real |Δ| ≥ 1.0 pt, family-wise p < 0.10, but real too thin or
  the bar not met.
- Otherwise CLOSED (re-open trigger: the cell's frozen cut on ≥ 8 forward days / ≥ 15 forward fills reproducing the sign).
- Market-wide (M) cells are sleeve on/off switches, not trade filters (window-units rule); their counts are read in days.
