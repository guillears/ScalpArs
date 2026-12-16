# DIST — two new entry tests: ① a walk-forward model on every recorded variable · ② chart-pattern features of the top (PRE-REGISTRATION, 2026-12-16)

Written and frozen BEFORE any outcome is computed for either test. Research only; no bot / config change.

**Operator:** "i was expecting something more sophisticated from the best quant in the world for a technical analysis over dist shorts" →
"yes pre-register and run both, theory first".

**Prior studies (re-used, not repeated):** DL 602 exhaustive 1D (710) + 2D (42,519 cells) · DL 726 exhaustive 3D (477,120 cells) · DL 639 / 738 /
739 theory 2D families · DL 651 crash × funding (the one pass, armed) · DL 748 VERY BIG sizing · DL 766 volume · today's candle ÷ ATR (FAIL).
UNIFIED_SHORT (11-18) ran walk-forward GAM / GBM models over EVERY 15m close of the short universe to find new triggers — never to rank DIST's own
fills. **New here:** ① a model ranking DIST's own fills against the candle-size ranking; ② features of the move BEFORE the signal (the shape of
the pump and the top), which no study recorded — every variable so far describes the signal candle or the entry moment.

## Theory of the trade
DIST shorts a pumped FRENZY coin at the moment holders start leaving (red 15m candle, ≥ 5 × volume, top traders cutting longs, RSI1h ≥ 74.07).
It wins when the top is a real distribution top — late buyers trapped, buyers exhausted, forced long exits — and loses when it is a pause in an
uptrend that the trend absorbs. Classic technical analysis reads a distribution top from the shape of the move into it:
- **Blow-off, not a staircase:** a vertical pump (most of the run in a few candles) has no base of holders below it → falls further.
- **Failed retest / lower high:** buyers tried to retake the top and failed → buyers exhausted.
- **Engulfing breakdown:** the red candle wipes out the last 2 h of gains → the late buyers of that range are trapped.
- **Volume divergence:** the last leg into the top rose on falling volume → the rally ran out of fuel.
- **RSI bearish divergence:** a higher price high with a lower 15m RSI → weakening momentum at the top.
- **Climax volume at the top:** the peak candle carried the largest volume of the 72 h → blow-off exhaustion.
- **Shooting star at the top:** a long upper wick on the peak candle → rejection.
- **First breakdown:** the signal comes on the first red candle after green ones (fresh unwind), not after a red run already priced in.

## Test ① — walk-forward model (does ANY combination of the recorded variables beat candle size?)
- **Data:** the 1,493 today's-stack DIST backtest fills (dist_backtest.csv keys ⨝ DIST_WL_2026-11-18_trades.csv.gz); target net_LIVE (Exit B,
  live costs). Features: every numeric entry-time column; EXCLUDED as outcomes / bookkeeping: T3A…T10F_*, LIVE_*, net*, in_*, p_fav, p_adv,
  reach, best_close, rec, label, group, entry_label, usd_per_10k, keep_strength, block*, orig_idx, half, day, ep, entry_utc, pair, entry_ms,
  is15, ep_on_ms, spike_ms, EXH, rk*, n_newer_above (any column known only after the entry is excluded; the list is printed with the result).
- **Walk-forward:** expanding window, refit each calendar quarter on every fill that CLOSED before the quarter starts (LIVE_x < start),
  predict the quarter; first predicted quarter 2025-Q1 (≈ 550 training fills). Features binned by training-set quantiles (16 bins).
- **Models:** GBM (the in-house depth-2 boosted trees of scripts/unified_short_model.py: 150 trees, lr 0.05, min leaf 30) and GAM (ridge
  additive on the same bins, λ 50). **Benchmark:** rank by candle size (−bar_ret_pct).
- **Reads (predicted fills 2025-01 → 2026-12):** fills ranked within their quarter into quintiles by score; Q5 / Q1 avg, Q5 − Q1; mean
  per-quarter Spearman IC; per half-year. Same for the candle benchmark.
- **PASS = the model holds information beyond candle size, ALL of:** (a) pooled Q5 − Q1 above the 95th percentile of a shuffled-target null
  (target permuted within the training set, 100 refits) · (b) model Q5 avg − candle Q5 avg > 0 with day-block bootstrap P ≥ 0.95 ·
  (c) Q5 − Q1 > 0 in ≥ 3 of the 4 predicted half-years. One model must pass on its own (no pick-the-best across GBM / GAM without the null).

## Test ② — chart-pattern features of the top (theory, directions fixed here)
Computed from the local futures 5m bars (frenzy_ta_build loader, no network) aggregated to 15m UTC bars; the signal bar = the 15m bar closing
at entry_ms; window = the 72 h of 15m bars BEFORE the signal bar; peak = the highest high in it; run low = the lowest low before the peak.
| # | feature | definition | predicted GOOD side |
|---|---|---|---|
| P1 | verticality | largest 3-bar (45 min) close-over-open rise inside [run low … peak] ÷ the whole run (peak ÷ run low − 1) | HIGH |
| P2 | retest | max high of the bars from peak + 2 to the bar before the signal ÷ peak − 1 (%), NaN if < 1 such bar | HIGH (closer to the top = failed retest) |
| P3 | engulf | (max high − signal close) ÷ (max high − min low) over the 8 bars before the signal (> 1 = breaks the 2 h range) | HIGH |
| P4 | red run | consecutive red 15m bars immediately before the signal bar | LOW (first breakdown) |
| P5 | volume divergence | mean quote volume of the last third of the run bars ÷ the first two thirds (run ≥ 9 bars) | LOW |
| P6 | RSI divergence | peak high > the highest high before peak − 4 bars ∧ RSI14(15m) at the peak < RSI at that earlier high (1 / 0) | 1 |
| P7 | climax | the peak bar or a neighbour (± 1) carries the window's largest quote volume (1 / 0) | 1 |
| P8 | top wick | upper wick ÷ range of the peak bar | HIGH |
- **Cuts:** continuous features → DESIGN (< 2025-07-01) terciles, frozen; binary → 1 vs 0. Coverage (non-NaN share) printed first; a feature
  with < 80 % coverage is reported, not tested.
- **Primary (1D):** per feature, GOOD − BAD tercile avg on HOLDOUT (≥ 2025-07-01). **2D:** the same inside each DL 639 candle bucket
  (VERY BIG ≤ −7.1 · BIG −7.1 … −3.0 · SMALL > −3.0). Family = all 1D + 2D tests (8 × 4 = 32), one-sided in the predicted direction,
  2,000 shuffles of net within HOLDOUT, max-t → PASS if the observed t exceeds the shuffled 95th percentile AND DESIGN has the same sign.
- **Model add-on:** Test ①'s GBM refit with P1–P8 added; Δ OOS Q5 − Q1 and IC vs without (descriptive unless Test ① passes).

## Decision bars (locked, unchanged)
- **Filter:** the blocked cell clears the EXPECTANCY bar — WR below DIST's breakeven WR (35.6 %, frozen DL 639) · mean < 0 with ≥ 95 %
  day-block confidence · ≥ 8 distinct days, no day / pair ≥ 50 % of the loss · N ≥ 15.
- **Size tilt:** Pattern-W gate (N ≥ 30 ∧ WR ≥ 70 % ∧ avg ≥ +0.10 ∧ total > 0); below it → shown beside the DL 748 VERY BIG tilt (before → after
  at one size X 0.609: DCR, max DD, worst day), operator decides, declared override only.
- Fail the luck test or reverse DESIGN → HOLDOUT = FAIL. Between → observe line at most. Never re-fit cuts on the data that failed them.
- Real DIST fills (12-16 export, 28 closed) shown for anything that passes, in-sample, never deciding.
