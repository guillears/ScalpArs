# HT × BTC crash — 2D theory test, pre-registered 2026-12-09 (before any 2D number was computed)

**Operator (B28 review, HT step):** "There must be a 2D variable, you are not thinking on the theory! we entered LONG when the whole market was massively crashing."

**Theory.** A short BTC drop inside a rising / neutral market is a dip that gets bought (alts snap back with BTC) — the 1D reads (BTC RSI < 35 good in the backtest) see this. The same drop inside a BTC downtrend is a cascade: forced long liquidations, alt correlation → 1, no dip buyers — a long on a hot alt has no bid under it. → HT should lose on **DROP ∧ DOWNTREND** and not on DROP ∧ not-downtrend.

**Frozen family (9 cells = 3 drops × 3 downtrends), all read at the last BTCUSDT-perp bar CLOSED before the HT entry:**
- DROP: D1 BTC ≥ 3 % under its 24 h high (1h highs) · D2 BTC 4h return ≤ −2 % · D3 BTC 1h RSI14 < 35
- DOWNTREND: T1 BTC daily EMA50 < EMA200 (closed days) · T2 BTC ≥ 15 % under its 30-day high · T3 BTC 1h close < 1h EMA200

**Cohorts:** the 2025–26 HT backtest on today's filters (reports/HT_FILTER_THEORY_AUDIT_2026-11-28.csv BACKTEST rows, FAILED_SPIKE out, dip ≥ 0.7, BURST out; net = +6 / −4 / 24 h) and the real fills on today's stack (master + B28, reports/BATCH28_REVIEW_2026-12-09_data/ht_cohort.csv).

**Read:** per cell zone (DROP ∧ DOWNTREND) vs rest, and DROP ∧ not-DOWNTREND; per half-year; day-clustered 90 % CI of zone − rest; family-wise shuffle null (labels shuffled across days, best |Δ| over the 9 cells, 2,000 draws); window count of the zone.
**Predicted direction:** zone mean < rest mean. A cell counts as SUPPORTED only if: backtest zone < rest with the 90 % CI upper bound < 0, family-wise p ≤ 0.10, the same sign in ≥ 3 of 4 half-years with zone rows, and the real fills agree in sign. Anything else = not supported (observe line at most). A filter still needs the locked bar (≥ 8 windows, breakeven WR, window-clustered 95 %, haircut, operator).
