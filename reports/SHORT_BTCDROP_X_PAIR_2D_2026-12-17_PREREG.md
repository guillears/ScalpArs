# EXH / NOSPOT — 2D: BTC 24 h drop × every coin variable (pre-registered 2026-12-17, before any number is computed)

Operator, after SHORT_AFTER_BTC_DROP_2026-12-17 (FAIL): "explore a 2D please, not only with BTC but with pair data too".

## Prior study check

| DL | what | verdict | new here |
|---|---|---|---|
| 694 (12-09) | EXH exhaustive 2D over every pair of 26 entry-time variables, MEDIAN quadrants, cell ≥ 60, 2,302 fills (pre DL 747 / 760 stack) | nothing beats the day-shuffle null (p 0.67) | the median of BTC's 24 h drop is ≈ −1 %: the drop zone could never form a cell. Here: BTC drop in fixed round buckets incl. ≤ −5 %, today's stack (1,649), and NOSPOT |
| 726 (12-11) | B29 EXH W/L 90 vars / 2,720 cells on real fills | 3 pass vs 4 by luck | backtest here |
| SHORT_AFTER_BTC_DROP (12-17) | ≤ −5 % zone alone | EXH zone −0.94 on 27 (p 0.003, CI through 0, real fills +2.15) · NOSPOT +0.79 | split the zone by coin state |
Coin × coin pairs are NOT re-run (DL 694 did them).

## Theory (written first)

The drop alone is not enough (real EXH fills in the zone won 8 of 13). A short after a BTC flush fails when the COIN is the squeeze candidate: crowded shorts on the coin (low / negative funding, long/short ratio falling, OI building), a thin book, or a coin that already gave back most of its pump (little left to fall). It works when the coin is still extended and crowded long (high run-up / far above VWAP, positive funding). Predicted loser cells: BTC ≤ −5 % × {low funding, low L/S, high OI ÷ volume, small q5 book, big off-peak}; predicted winner cells: BTC ≤ −5 % × {high run-up, high funding}.

## Design (frozen)

- Cohorts: EXH = the DL 763 today's-stack cohort (1,649) joined to the coin features of reports/BATCH28_REVIEW_2026-12-09_data/exh_crowded_2d.pkl on (pair, entry_ms); NOSPOT = the DL 763 cohort (529) with its own bt_trades.pkl features. Coverage printed; unscored fills are NOT "rest" — each 2D table uses only fills scored on that variable.
- BTC axis (fixed, round): last closed BTC 1h close vs its 24 h high: **≤ −5 % · −5 … −2 % · > −2 %** (same read as SHORT_AFTER_BTC_DROP).
- Coin axis: every coin-level entry-time variable, split in terciles on the sleeve's scored fills.
  - EXH (18): q5, fund, vd, rsi15, atrp, h_since, vol24, vs_vwap, run_pct, off_peak, ssc, f_last, oi_usd, oi_vol, ls_top_acc, ls_top_pos, ls_glob, taker_1h.
  - NOSPOT (33): atrp, vol24, q5, vd, dd_hi, peak_age_h, vwap_gap, ret15m, ret1h, ret4h, ret24h, rsi15, hrs_since_spike, volmult, rise_on_to_hi, rsi1h, turnover, oi_chg15m, oi_chg1h, oi_chg4h, oi_vs_max, oi_vol, topP, topP_chg1h, topP_chg4h, topA, topA_chg4h, glA, glA_chg1h, glA_chg4h, taker1h, prem1h, f_last (mcap excluded: today's supply = look-ahead).
- Cell statistic: t of (cell mean − mean of the other scored fills), day-clustered SE. Cells with N < 15 are shown but not tested.
- Family-wise null: 300 permutations shuffling whole DAYS of outcomes among days (features fixed) → 95th percentile of the max |t| over all tested cells of that sleeve.

## Pass (a cell becomes a candidate only if ALL)

1. |t| > the family 95 % threshold and cell mean < 0 (a block) — or > 0 (a size-up, information only: no multiplier proposals from this).
2. N ≥ 15 on ≥ 8 days; no day or coin ≥ 50 % of the cell's loss.
3. DESIGN (entries before 2026-01-01) and HOLDOUT (2026) both: cell mean < 0 and below the rest.
4. Expectancy bar: cell WR < the sleeve's breakeven WR.
5. Blocking it: sleeve %/day (one size) not worse and max DD not worse.
6. Real fills (B30 today's stack + newer) scored on the same variable from their stamps, where the stamp exists: not contradicting (cell not positive with 80 % LB > 0). If no stamp → stated as untestable live, and the cell can be at most an observe line.
A passing cell → OBSERVE candidate (operator decides); nothing ships from a 2D screen. No pass → NO CHANGE.
Reported beside: the theory cells' values, the top 10 cells by |t| per sleeve.

## Addendum 1 (after the first run, before reading any other cell)

`fund` in exh_crowded_2d.pkl is the funding PAID during the trade (known only after entry; DL 694 flagged the same leak) — it produced a t −12.4 cell from fast stops paying no funding. It violates this PREREG's "entry-time" definition → removed from the EXH list; the theory's funding cells use `f_last` (last settled rate before entry). Re-run in full; the first run's numbers are void.
Blind spots of the EXH feature file on today's-stack fills (0 % scored, not tested): rsi15, h_since, vol24, vs_vwap, run_pct, off_peak.

## Addendum 2 (pre-commit deep review)

NOSPOT `turnover` = 24 h volume ÷ mcap computed from TODAY's circulating supply (the NOSPOT_SLEEVE2 builder lists it as look-ahead, like mcap) → removed from the NOSPOT list; full re-run. Its best cell had been t +2.60 (no pass).
