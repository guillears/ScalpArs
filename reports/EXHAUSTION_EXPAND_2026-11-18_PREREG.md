# EXHAUSTION EXPAND — PRE-REGISTRATION (frozen 2026-11-18 03:52 UTC, before any result of this study was computed)

Research only. No bot code, config, templates, tests or CLAUDE files are touched; nothing is committed.
Scripts: `scripts/exh_expand_*.py`. Data: `reports/EXHAUSTION_EXPAND_data/`. Report: `reports/EXHAUSTION_EXPAND_2026-11-18.md`.

## Question
EXHAUSTION_SHORT (RSI14 15m back below 70 on a Frenzy coin, vol_decay ≥ 0.6366, spot_share_chg < −0.0066; TP min(3·ATR, 5 %),
SL min(1.5·ATR, 5 %), 24 h) trades 3.7/day. Can the same edge be traded MORE often at a good win rate?

## Reference (not a candidate)
**REF** = EXHAUSTION_SHORT exactly as frozen in SPOT_SHARE_DEEP (sizing section). Reproduction check before anything else: on blocks
C + A + DESIGN + B my re-implementation must give N within ±3 % of 3,862 and pooled avg within ±0.05 of +0.431 at $1k modelled
slippage. If it does not, the build is wrong and is fixed before any expansion result is read.

## Expansion families (all SHORT; entry = next 5m open after the signal bar CLOSES; market/taker)
Eligibility for X1–X3, X5 (identical to the catalog / REF): the signal bar closes inside a Frenzy window [episode on, spike + 72 h)
of the validated live-engine walk, 24 h quote volume ≥ $20 M, ATR finite.
`vol_decay` (vd) = trailing-1h quote volume ÷ the max trailing-1h quote volume since the episode's on-bar (as of the last closed 5m bar).

| id | entry | theory |
|---|---|---|
| X1 | RSI14X-15m + vd ≥ 0.6366, **no spot filter** (coins without a spot market included) | the spot filter inverted on HOLDOUT-C; vd carried the edge, so dropping spot adds the no-spot coins (BLESS-type) and the spot "blocked" side |
| X2 | RSI14X-**5m** + vd ≥ 0.6366, no spot filter | the same exhaustion seen earlier / more often on the faster clock |
| X3a | BBRE-15m (close back inside the upper 2σ band) + vd | a different exhaustion read of the same event |
| X3b | VSW-15m (red candle on ≥ 5× the 20-bar avg volume) + vd | climax-volume rejection candle |
| X3c | STOCH-15m (%K crosses below %D from %K > 80) + vd | faster overbought turn |
| X3d | RSI14X-**1h** (1h RSI14 crosses from > 70 to ≤ 70 at a closed 1h bar) + vd | slower, larger-scale exhaustion |
| X4 | RSI14X-15m + vd24 ≥ 0.6366 on **non-Frenzy** bars of any USDT perp: the bar is outside every Frenzy window of that pair, \|24 h close change\| ≥ 15 % OR 24 h high/low range ≥ 20 %, 24 h quote volume ≥ $20 M. vd24 = trailing-1h quote volume ÷ max trailing-1h quote volume over the previous 24 h | exhaustion after ANY big move, not only Frenzy-flagged ones |
| X5 | X1 at vd ≥ 0.40 / 0.50 / 0.75 (0.6366 = X1) | DESCRIPTIVE frequency-vs-edge curve only; never selectable, never in the combination |

## Exits (X6) — every family × every exit, 24 h time stop
ATR = 15m ATR14 of the last closed 15m bar at entry, as % of the entry open (the same ATR for 5m / 15m / 1h signals).
- **EA** TP min(3·ATR, 5 %) · SL min(1.5·ATR, 5 %) (the REF exit)
- **EB** TP min(3·ATR, 3 %) · SL min(1.5·ATR, 5 %)
- **EC** fixed TP 3 % · SL 3 %
- **ED** fixed TP 5 % · SL 5 %

Cells: 7 families (X1, X2, X3a–d, X4) × 4 exits = **28 pass-eligible cells**; X5 = 12 descriptive cells; REF = 4 reference cells.
The family-wise null runs over all 44 cells.

## Blocks
- **HOLDOUT-D (clean, read once at the end):** entries 2023-07-01 → 2023-12-31. Frenzy episodes with spikes in that range, built with the
  validated walk (`study_frenzy_swing_short_walk.walk`, unchanged; T0 2023-05-01), every USDT perp of data.binance.vision incl. delisted.
- Seen: C 2024-01 → 05 · A 2024-06 → 12 · DESIGN 2025-01 → 2026-06 · B 2026-07 → 2026-11-17.
- Half-years by entry date: 23-H2 (= D), 24-H1, 24-H2, 25-H1, 25-H2, 26-H1, 26-H2.
- Plumbing runs use only the seen blocks. HOLDOUT-D enters only the single final run, after the code is frozen.

## Fills and costs
- Entry at the next 5m open + modelled slippage s = max(0, −0.042 + 0.276·√(500 ÷ Q5)) % (Q5 = median 5m quote volume of the 12 bars
  before entry; $500 notional); the same s on taker exits (stop, time). TP = maker limit, filled only when the low trades ≥ 1 tick through.
- Stops gap-aware (fill at the worse of the stop level and the bar open). Fees 0.05 % taker entry, 0.05 % taker exit / 0.02 % maker TP.
- Real funding from data.binance.vision fundingRate files; a missing pair-month is charged 0.05 %/8 h against the position.
- Variants: flat 0.10 % and 0.20 % per taker side (replacing the model).
- One position per pair per cell (greedy, busy until exit). Trades counted per cell.

## Pass bar (all 8 required, per cell, at modelled slippage unless stated)
1. HOLDOUT-D mean net > 0.
2. Every half-year 23-H2 … 26-H2 mean > 0 (a half-year with N < 10 fails).
3. Best-5 %-of-trades removed: pooled mean > 0.
4. No single pair and no single calendar day carries > 10 % of the pooled net profit.
5. Beats random entries: each trade gets 20 random entries from the same pair-episode (X4: same pair-move segment), on bars passing
   the same filter (same signal-free eligibility + same vd threshold), same exit and costs; one-sided p < 0.05 that real mean > random
   mean (2,000 matched resamples).
6. Family-wise null over all 44 cells: max-T over cells of the matched-random resamples; adjusted p < 0.05.
7. Kelly after DAILY clustering > 0: WR floor = one-sided 95 % Wilson floor with n = the number of distinct entry days (k = WR × n);
   bet-form f = p_floor − (1 − p_floor) ÷ b (b = avg win ÷ avg loss); f > 0. Size = f ÷ avg loss ÷ (p90 entries per day).
8. Pooled mean > 0 at flat 0.20 % slippage.

## Deliverables / decision rules (frozen)
- Every cell: trades/day · WR · breakeven WR · avg win / loss · avg net per block · half-years · the 8-item grid.
- **Frequency answer:** from the PASSING cells (X1–X4 only, at most one exit per family), greedy by trades/day (ties → pooled avg):
  add a cell only if the merged sleeve keeps every half-year > 0 and D > 0. Merge rule: chronological, one position per pair across the
  whole sleeve; simultaneous entries on one pair → the cell with the higher DESIGN avg. Report trades/day, its daily compound return at
  ¼ Kelly-after-daily-clustering (one size, every calendar day), worst day / week / max drawdown on $1,000, and overlap with REF-EA
  (same pair, entry within ±1 h) and with Flatbase (same pair, ±1 h).
- Event-study charts for the best 3 cells (passing cells first, by pooled avg; else the 3 best by D-mean among the 28).
- HUMA / BLESS 2026-11-15 → 17 replay for those cells.
- Build-ready spec sheet for any passing expansion. If nothing passes: verdict NOT PROVEN / OBSERVE, with what failed.
- In-sample haircut 30–50 % on any seen-block number quoted as an expectation.
