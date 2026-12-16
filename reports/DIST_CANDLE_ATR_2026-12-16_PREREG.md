# DIST — the red candle measured in the coin's own ATR (PRE-REGISTRATION, 2026-12-16)

Written and frozen BEFORE any outcome is computed on the candle ÷ ATR variable. Research only; no bot / config change.

**Question (operator, after VTHO 12-16 04:00 UTC, DIST −6.03 % stopped in 45 min, signal candle −2.25 % on a 15m ATR of 4.26 %):**
"there is no 2D here? theory first of what's the trade about" → "yes pre-register and run it, theory first".

**Prior studies (not repeated):** DL 639 (candle size × close-at-low / OI / funding / top traders / room above base / BTC / volume: 0 / 7) ·
DL 688 / 748 (VERY BIG ≤ −7.1 % sizing; operator "wait for the 30-fill read") · DL 752 (76 variables W/L on the batch, nothing beats luck) ·
DL 766 (volume multiple × candle: more volume adds nothing inside the big candle). **New here:** the candle has always been measured in plain
% for every coin; never relative to the coin's own volatility.

## Theory of the trade
DIST shorts a pumped FRENZY coin (RSI1h ≥ 74.07) on a red 15m candle with ≥ 5 × the 20-candle volume while top traders cut longs. It pays when
the candle is a real distribution shock — holders leaving faster than the trend can absorb, with forced long exits feeding the drop — and fails
when the candle is ordinary noise that the uptrend absorbs and squeezes back. A −3 % candle is a shock on a calm coin and an everyday wiggle on
a wild one, so the shock should be read in the coin's own units: the candle's size in 15m ATRs.

## Hypotheses (directions fixed here)
- **N1 — shock in own units.** z = −bar_ret_pct ÷ atr15_pct (the signal candle's % move in 15m ATR(14) units, ATR as the engine computes it at
  the signal candle — it includes the candle itself, as live). Predicted: higher z = better short (HIGH − LOW > 0).
- **N2 — z carries the information inside every % bucket.** Inside each frozen DL 639 bucket (VERY BIG ≤ −7.1 · BIG −7.1 … −3.0 · SMALL > −3.0):
  z ≥ the cut better than z below it (same sign in all three). Converse read (descriptive): inside each z bucket, does the plain % still sort?
- **N3 — noise stops (mechanism, descriptive only, never a filter on its own).** Low-z fills hit the stop more often and faster: share of fills
  stopped (LIVE_k = 1) and stopped within 2 h, by z bucket.

## Frozen cuts (round, set before looking at z)
z buckets: **LOW z < 1.0** (candle smaller than one ATR) · **MID 1.0 ≤ z < 2.0** · **HIGH z ≥ 2.0**. N2 splits each % bucket at **z = 1.5**.
Quintiles of z shown as a dose-response (descriptive, not a decision cut).

## Data
- Backtest: the 1,493 today's-stack DIST fills (reports/TP4_EXH_DIST_2026-12-12_data/dist_backtest.csv keys) joined to
  reports/DIST_WL_2026-11-18_trades.csv.gz; outcome net_LIVE (Exit B with live costs, as DL 748); exit kind LIVE_k (1 = stop), exit time LIVE_x.
  DESIGN < 2025-07-01, HOLDOUT ≥ 2025-07-01 (as DL 639).
- Real: every closed DIST fill of exports_archive/scalpars_orders_paper_2026-12-16_12-36-24.csv (z = −entry_dist_bar_ret_pct ÷ entry_dist_atr_pct;
  booked %, as traded). In-sample (VTHO motivated the question) — shown, never decides.

## Reads
1. Per z bucket and quintile: N · WR · avg · Σ · stop share · stopped ≤ 2 h; DESIGN / HOLDOUT; half-years.
2. N1 primary: HIGH − LOW avg on HOLDOUT, day-block bootstrap 95 % CI (2,000, fixed seed).
3. N2: inside each % bucket, (z ≥ 1.5) − (z < 1.5) on HOLDOUT.
4. Luck test: 2,000 shuffles of net within the HOLDOUT; family = the 4 primary t-stats (N1 + 3 N2 cells), one-sided in the predicted direction;
   pass = observed max t above the 95th percentile of the shuffled max.
5. Before → after at one size (X = 0.5 × 0.24375 × 5 = 0.609, DCR over every calendar day, max DD, worst day): ① block LOW z · ② HIGH z × 1.5 ·
   compared at equal drawdown with the DL 748 VERY BIG × 1.5 tilt. Backtest (full / DESIGN / HOLDOUT) and the batch.
6. Concentration of any blocked cell: top pair / top day share of its loss, distinct days.

## Decision bars (locked, unchanged)
- **Filter (block LOW z):** the locked EXPECTANCY bar on the blocked cell — WR below DIST's breakeven WR (35.6 %, frozen in DL 639) · mean < 0
  with ≥ 95 % confidence by a day-block bootstrap · ≥ 8 distinct days, no single day / pair ≥ 50 % of the loss · N ≥ 15 — plus the luck test.
- **Size tilt (HIGH z):** the Pattern-W multiplier gate (N ≥ 30 ∧ WR ≥ 70 % ∧ avg ≥ +0.10 ∧ total > 0); below it → reported as a sizing
  option beside DL 748 (operator decides, declared override only).
- A hypothesis failing the luck test or reversing DESIGN → HOLDOUT = FAIL. Anything between → observe line at most. Never re-fit the cuts.
