# DIST — red 15m candles at 4–5 × volume vs ≥ 5 × (pre-registered 2026-12-15, before any outcome is read)

Operator: "We lost a good short here" (STRK 12-15 12:45 UTC, DIST_NOT_VSW 4.65 × < 5) → "yes check DIST 4-5x volume in backtest".
Prior-study check: the 5 × multiple (VSW15, DL 586 frozen rule from LEADS_DEEP L1) has never been varied; DIST W/L screens (DL 602 / 627 / 639 / 688 / B29_DIST_WL / B29_DIST_3D) tested `vmult15` only INSIDE the ≥ 5 × cohort. New: the 4 … < 5 × band (and 3 … < 4 for information).

## Theory
The VSW candle is "the pump being sold": a red 15m candle on a volume surge. A 4–5 × red candle is the same event with a little less volume. If the edge comes from the selling event itself, 4–5 × behaves like ≥ 5 × (a little weaker). If it comes from capitulation-size volume, 4–5 × is weaker / unprofitable. One live near miss (STRK) is the motivation and is never counted.

## Data
reports/UNIFIED_SHORT_data/pool.pkl (every 15m close of the DIST universe, `vmult15`, `LIVE_*` exit). Cohort rule = today's DIST stack except the volume multiple: is15 ∧ red candle ∧ top_pos_chg4h ≤ −0.01097 ∧ vol24 ≥ $20M ∧ rsi1h ≥ 74.07 ∧ not the DL 651 crash-funding block, one position per coin. Net = the pool's LIVE exit with the same costs for every band. **Validation before any band result:** the ≥ 5 × band built this way must reconcile with the canonical today's-stack DIST backtest (THEORY6_ADD1 bt_dist, 1,493) on count and per-fill net; disagreements listed.

## Test (bands frozen: [4, 5) decides; [3, 4) information)
LOWER TO 4 × CANDIDATE (operator decides) only if ALL, for the 4–5 × band:
1. avg net > 0 and the one-sided 95 % day-block lower bound > 0;
2. positive in both DESIGN (< 2026) and HOLDOUT (2026);
3. adding it (one position per coin across both bands) leaves %/day at one size (X 0.609) higher and max DD / worst day not worse;
4. N ≥ 30 on ≥ 15 days.
Else → NO CHANGE (5 × stays).

## Addendum 1 (operator: "what about 4.5?", written after the 4–5 × result, before this read)
Same four legs on the 4.5 … < 5 × band and the rule at 4.5 ×. Post-hoc (the split was asked after 4–5 × failed) → even a pass is OBSERVE at most, never an arm.
