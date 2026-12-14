# WILLY_HT — market-regime study ("does the pump market follow through?") — PRE-REGISTRATION (written 2026-12-14, BEFORE any outcome was computed)

Operator 12-14: "still not clear this variability between years! are you 100 % sure you are considering all macro filters?" → "yes pre-register and run
it, theory first". Research only, no bot change.

## Prior-study check
Live macro filters already in the HT backtest (DL 701 / HT_BACKTEST_REAUDIT 12-14): MARKET_CRASH (353 / 353 hours parity), funding guard (DL 566);
bearish-day block n/a (HT exempt). Tested and refuted on the 2-year HT backtest: BTC daily states (DL 693), BTC drop × downtrend 2D (693), breadth
> 80 % bearish (713), market-reversal / coin-strength 2D (713), 2,244-cell W/L search incl. macro (713). NEW here: market PUMP FOLLOW-THROUGH, alt vs
BTC strength, pump frequency — the sleeve's own trade thesis read as a market state — plus the month-by-month tape comparison (sleeve-kill ③ ④).
NOT used (operator rule, no streak switches): the sleeve's own recent results — every variable below is market-wide, computed from all FRENZY
spikes / all coins, never from HT's trades.

## Theory
HT buys the first red 5m bar after a FRENZY spike and needs the pump to CONTINUE to +6 % net before −4 %. Its edge should exist only in a market where
pumps follow through (momentum / alt-season) and vanish where pumps fade straight back. Market character persists for weeks → whole half-years flip.

## Variables (all known at the HT entry T; market-wide; window = UTC day)
- **R1 PUMP FOLLOW-THROUGH (main):** over every FRENZY spike (all coins; reports/B29_DIST_PARITY_2026-12-11_data/allspk_ext.csv, extended to 12-14 with
  the same generator if needed) whose spike bar is in [T − 7 d, T − 24 h) (24 h follow-up CLOSED by T): the median 24 h drawdown from the post-spike
  peak (DL 744's P1 definition, reports/DIST_PUMP_STATE_2026-12-12_data/spikes_retrace.csv). Zones (round, fixed): **HOLDING** median retrace
  > −10 % · **MIXED** −15 … −10 % · **FADING** ≤ −15 %. Predicted: HT best in HOLDING, worst in FADING.
- **R2 ALT vs BTC STRENGTH:** median 7-day return of the top-100 USDT perps by quote volume (ex BTC / ETH) minus BTC's 7-day return, at the last
  closed daily bar before T. Sign first (alts stronger > 0 = predicted better), then round buckets ≤ −5 / −5 … +5 / ≥ +5 pts.
- **R3 PUMP FREQUENCY:** number of FRENZY spikes (all coins) with the spike bar in [T − 7 d, T) ÷ 7 = spikes per day. Buckets = DESIGN terciles
  of the HT signals' values (outcome-blind; frozen in an addendum line below BEFORE any outcome is read). Predicted: more pumps = better.

## Data and cohorts
HT backtest on today's stack = the re-audit generator G extended to 12-14 (reports/HT_BACKTEST_REAUDIT_2026-12-14_data; 363 signals) and the
12-09 rebuild (333 after the funding guard) — both shown; G decides where they differ (it extends to today). DESIGN = entries before 2026-01-01,
HOLDOUT = 2026-01-01 → 2026-12-14. Real HT fills on today's stack (38 + new) shown per zone in WINDOW units (in-sample, never decisive).

## Pass bar (a market-wide variable = a sleeve ON / OFF or SIZE switch, judged in WINDOW units)
For the predicted-bad zone of R1 (FADING), R2 (alts weaker, sign) and R3 (low tercile), each alone: ① zone avg < 0 and rest avg > 0 on DESIGN AND
on HOLDOUT · ② zone − rest < 0 with the two-sided 95 % DAY-BLOCK CI below 0 on the full 2 years (Bonferroni over the 3 variables → 98.33 %) ·
③ ≥ 8 distinct episodes (zone runs merged over gaps ≤ 3 days) and no single episode ≥ 50 % of the zone loss · ④ switching the sleeve OFF in the
zone raises the one-size DCR (X = 1.4625) AND lowers max DD on the full span, and on ≥ 3 of 4 half-years · ⑤ dose: the middle bucket sits between.
A pass = OBSERVE line candidate (haircut 30–50 %, fresh windows confirm before any arm; operator decides). Also reported, not decisive: the same
zone at ½ size (a size switch) on DCR / max DD.
## Descriptive (no pass / fail)
Month-by-month table (2025-01 → 2026-12): HT backtest N · WR · avg · DCR beside R1 / R2 / R3, BTC 30-day return, BTC vs 30-day high, breadth —
which market features the good and bad months share (sleeve-kill ④ tape comparison), and the cross-correlation of monthly HT avg with each.
## Addendum (filled before any outcome is read): R3 DESIGN tercile cuts = 8.86 / 11.71 spikes per day (computed 2026-12-14 14:56 UTC from the 119 DESIGN signals' R3 values of the G-363 cohort, net column dropped — before any outcome was read; low < 8.86 ≤ mid < 11.71 ≤ high).
