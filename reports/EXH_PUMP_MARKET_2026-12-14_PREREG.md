# EXH × "are pumps being bought?" — three market-state variables + the BTC ≥ 30 % drawdown observe line — PRE-REGISTRATION (written 2026-12-14, BEFORE any outcome of these variables)

Operator 12-14: "think better about the theory of this trade please!" → "yes do both, theory first". Research only (the study); the observe line is
alert-only (no trading effect).

## Theory
EXHAUSTION_SHORT (EXH) shorts a FRENZY coin when its pump runs out of fuel (15m RSI back below 70, decaying volume, spot share falling). Its edge is
that NO NEW BUYER rescues a tired, futures-led pump — so it is a bet on the MARKET's appetite for pumps, not on the coin. In a bleed (11-18 → 12-02)
pumps were sold → EXH paid; in the post-capitulation RELIEF after 12-03 → 12-05 (BTC +7.8 % / +6.6 % days, still 30–37 % under its 30-day high) fresh
money and crowded shorts re-pumped tired pumps (MIRA 12-14: exhausted 15:15, +70 % an hour later) → EXH lost. Prediction: EXH is WORSE when the market
is buying pumps.

## Prior-study check
BTC daily states / BTC RSI at entry (DL 735, 752: refuted for EXH) · market breadth (DL 643 / 650 BEAR80 armed) · EXH × BTC previous-day return (DL 752:
refuted) · EXH × BTC ≥ 20 % under its 30-day high (DL 752: 99 · +0.77 vs +1.46, 3 / 3 halves worse, profitable — observe candidate; in B30 EVERY EXH fill
was ≥ 20 % → no split) · pump retrace as a state: DIST (DL 744, refuted), HT (DL 755, opposite) — NEVER for EXH. NEW: P1 second-leg rate, P2 relief
state, P3 pump retrace for EXH.

## Variables (all market-wide, known at the EXH signal time T; window = UTC day; episodes = state runs merged over gaps ≤ 3 days)
- **P1 SECOND-LEG RATE (main):** over every FRENZY coin (all coins, not our fills) with a 15m RSI(14) cross from > 70 to ≤ 70 whose cross bar closed in
  [T − 7 d, T − 24 h) (24 h follow-up CLOSED by T): the share that printed a high ABOVE the max high of the 3 h before the cross within 24 h after it
  (a second leg). Zones (round): **≥ 50 %** (pumps re-pump → predicted WORSE) · 30 … 50 % · **< 30 %**. Needs ≥ 10 crosses in the window, else unscored.
  (It is a market state measured on all coins' price paths — not EXH's trades or P&L; the operator's no-streak rule is respected and stated.)
- **P2 RELIEF STATE:** BTC's last closed daily close ≥ **+8 %** above its 7-day low (min of the last 7 closed daily lows) AND ≤ **−20 %** under its
  30-day high (max of the last 30 closed daily highs). Zone = RELIEF (predicted WORSE); rest = not.
- **P3 PUMP RETRACE:** DL 744's P1 definition (median 24 h drawdown from the post-spike peak over FRENZY spikes in [T − 7 d, T − 24 h)); zones (round, the
  HT study's): HOLDING > −10 % · MIXED −15 … −10 % · FADING ≤ −15 %; predicted: HOLDING / MIXED worse than FADING for EXH.
## Data, statistics, pass bar
EXH backtest: the 1,672 kept fills (today's TP 7 exit, THEORY6 cohort); real: B30 batch EXH fills on today's stack (in-sample, shown first). Spikes /
crosses: the FRENZY spike set (reports/B29_DIST_PARITY_2026-12-11_data/allspk_ext.csv, extended if cheap) + futures 15m / 5m klines (local caches first).
Pass bar = the WINDOW-UNIT switch bar of reports/HT_REGIME_2026-12-14_PREREG.md (zone avg < 0 and rest > 0 on DESIGN < 2025-07 AND HOLDOUT · zone − rest
two-sided day-block CI below 0, Bonferroni over 3 → 98.33 % · ≥ 8 episodes, none ≥ 50 % of the zone loss · OFF / ½-size in the zone raises one-size DCR
(X = 0.609) and lowers max DD on the full span and in ≥ 3 / 4 half-years · dose). A worse-but-profitable zone = SIZE information (½ size reported).
A pass = OBSERVE line first (OBSERVE-FIRST rule), operator decides.

## The observe line (registered with this file): EXH_BTC_DD30
Zone = EXH fills whose `entry_btc_off30d_high_pct` stamp (BTC vs its 30-day high at entry) is **≤ −30 %**; sensitivity ≤ −35 % (reported). Cohort = EXH
fills opened ≥ the registering commit + 10 min (B30's 24 · 42 % · −0.42 vs 31 · 65 % · +2.18 = registration evidence, IN-SAMPLE, never counted).
Read in WINDOW units: frozen once at ≥ 15 zone fills on ≥ 8 UTC days AND ≥ 2 zone episodes: zone avg < 0 ∧ < rest avg ∧ the day-block one-sided 90 %
upper bound of zone − rest < 0 → HALF-SIZE CANDIDATE (operator decides; never automatic) · zone avg ≥ rest avg → RETIRED · else KEEP OBSERVING.
Backtest prior (stated, never counted): the 2-year EXH backtest holds 1 fill at ≤ −30 % — the regime is outside the history, so only forward fills can
decide.
