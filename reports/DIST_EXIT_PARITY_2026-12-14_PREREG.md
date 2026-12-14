# DIST exit parity — pre-registration (2026-12-14, written BEFORE any variant outcome was computed)

Operator 12-14: "In DIST I want to see the different exit strategies — I still think the backtest might be wrong and might not capture the
real-time exit the same as the current batch." Research only, no bot / config change.

Known before writing this file (disclosed): the booked outcomes of the 25 real fills (7 TP at 10 %, 18 stops, every fill's own TP = 10 %),
the DL 726 parity result (12 matched fills, real −1.62 vs backtest −1.74) and the DL 721 / 728 / 732 / 645 verdicts on quick TP, TP 4/5 and trail.

## Cohort
Real DISTRIBUTION_SHORT CLOSED fills, export `exports_archive/scalpars_orders_paper_2026-12-14_11-43-16.csv`: ALL 25 (11-19 → 12-13) and
KEPT 21 (today's filters remove NAORIS 11-19, EVAA 11-19, BLESS 11-21, PORTAL 11-27 — `reports/B30_TODAY_STACK_2026-12-14_data/today_stack.csv`).
Entry = the real fill price `entry_price` at `opened_at`; levels = the fill's own stamps `entry_dist_tp_pct` / `entry_dist_sl_pct`
(`entry_dist_atr_pct` for reference). KEPT 21 decides; ALL 25 shown beside it.

## Data (one source for all three resolutions)
Binance USDⓈ-M FUTURES aggTrades only (data.binance.vision daily files; the fapi aggTrades endpoint for the last hours not yet archived).
1m and 5m OHLC bars are BUILT FROM THE SAME TRADES, so the three resolutions differ only in resolution / convention, never in data.
A sample is checked against fapi 1m klines. Never spot.

## Walk conventions
- **ticks**: every futures trade with time ≥ the fill second, in order. Stop: a trade ≥ the stop line → exit at that trade's price (taker).
  TP: a trade ≤ the TP line − 1 tick → exit at the TP line (maker).
- **1m** and **5m** (the BACKTEST convention, `unified_short_build.exits` / `dist_exit_sim.sim_trade`): bars from the bar CONTAINING the fill
  (its range includes the seconds before the fill, as the backtest's entry bar does); per bar the stop is checked first on the HIGH
  (exit at max(bar open, stop) — gap-aware), then the TP on the LOW (≤ line − 1 tick); a bar touching both = STOP.
- Dynamic stops (BE / trail) use the best low of the bars BEFORE the current one (`sim_trade`: best low updates after the bar); on ticks
  that is every earlier trade.
- Time exit (24 h, or the variant's hold): the last price before fill + hold (close of the last bar opening before it).
- Fill parity vs booked uses `scout_dist_tp_shadow.walk_x` as is (1m from the minute after the fill, 0.05 % trade-through) and the tick walk.

## Cost model (identical for all three resolutions)
net % = gross short return from the real fill price − 0.05 entry fee − exit (maker TP 0.02 | taker stop / trail / time 0.05 fee + 0.10 slip)
+ funding (fapi fundingRate settlements between fill and exit, short receives a positive rate). No entry slip (the real fill price already
carries it). The backtest (1,493 fills) uses its own model: entry at the 5m / 1m bar open + 0.10 slip, same fees / exit slip, real funding.

## Variants (fixed before computing)
V0 today Exit B (TP min(20 × ATR, 10) maker / stop min(1.5 × ATR, 6) / 24 h) · V1 TP 4 · V2 TP 5 · V3 TP 7 (V1–V3: Exit B stop, 24 h) ·
V4 quick TP: +4 % (maker) if reached within 5 min of the fill and before the stop, else Exit B (DL 721 rule) · V5 breakeven: once the best
low is ≥ 3 % below the fill, the stop moves to the fill price (taker) · V6 trail: armed once the best low is ≥ 4 % below the fill, stop =
min(own stop, best low × 1.02) (taker) · V7 Exit B with a 12 h time stop · V8 Exit B with a 4 h time stop · V9 Exit B TP with a fixed 4 % stop
· V10 Exit B TP with a fixed 8 % stop.
On 1m / 5m V4 = TP 4 hit within the bars that open before fill + 5 min (1m: 5 bars incl. the fill bar; 5m: the fill bar only) — a stated
resolution limit, part of what this study measures.

## Questions and pre-registered tolerances
1. **Booked parity** (before any variant number): V0 tick walk and the `walk_x` 1m walk vs booked — same outcome (TP / stop) and
   |walk − booked| ≤ 0.5 %/fill counted; every miss explained.
2. **Level faithfulness** per variant on KEPT 21: |mean(tick − 5m)| ≤ 0.30 %/fill = FAITHFUL; also tick − 1m, and the number of fills
   whose outcome changes (TP ↔ stop / other).
3. **Ranking faithfulness**: the 5m convention ranks the 11 variants like ticks iff Spearman ρ(tick avg, 5m avg) ≥ 0.80 AND the sign of
   every variant's Δ vs V0 agrees on ≥ 9 of 10 variants. Same read for 1m vs 5m on the 1,493 backtest fills (big-N resolution check).
4. **Does any exit beat Exit B?** A variant "beats V0" only if ALL: batch ticks KEPT 21 Δ Σ > 0 AND backtest (1,493) Δ avg > 0 on the
   1m path AND it beats V0 in ≥ 5 of 7 backtest half-years. Shown, never deciding alone: one-size DCR (X = 0.609, r_d = Σ net × X / 100 on
   the exit day, every calendar day 11-18 → 12-14), max DD, two-sided 95 % day-block bootstrap CI of the batch Δ (3-day blocks), leave-one-out
   range, losers saved vs winners cut. N = 21 is far below the locked gates: a batch pass is an observe candidate at most, never a ship.
