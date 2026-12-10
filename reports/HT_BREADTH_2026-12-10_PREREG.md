# HT × market breadth — PRE-REGISTRATION (written 2026-12-10, before any outcome was computed)

**Question (operator):** do FRENZY_WILLY_HT longs opened when the market is broadly bearish (`entry_bear_pct` > 80) do worse?
**Trigger fill:** SKYAI HT 12-10 08:55 (bear_pct 91.1, BTC 5m RSI 15.6, −4.03 stop in 12 min). It is IN-SAMPLE for every real-fill read
and is reported with and without; no cut is chosen around it.

**Theory:** with > 80 % of the top-50 perps' 5m EMA20 falling (the market falling over the last ~15 min), a pumped alt's dip buyers face
market-wide sell flow; the dip HT buys keeps dipping → stop. Counter-theory: a market-wide flush is the dip HT wants (capitulation buy),
and the coin's own spike demand dominates the 24 h hold.

**Breadth definition (fixed):** `entry_bear_pct` = the bot's stamp (share of the top-50 USDT perps by 24 h quote volume whose 5m EMA20
fell > 0.02 % over 3 bars). Backtest: the EXH_BREADTH_2026-11-25 rebuild (same statistic from the local 5m store, last CLOSED bar,
parity corr 0.955 vs the stamp). NULL stamp = UNSCORED, never counted as "rest".

**Reads (no others):**
- R1 zone = bear_pct > 80 (strict; the EXH_BEAR80 cut, fixed) vs rest (scored, ≤ 80).
- R2 zone = bear_pct > 90 (dose check only; not a separate ship candidate).
- R3 dose-response: thirds of the cohort's own bear_pct distribution (per source) + sign granularity (bear_pct > bull_pct vs not).
  Monotone worsening toward high bear % = supports theory; non-monotone = confound.
- R4 overlap with MARKET_CRASH: how many R1 fills the crash guard (services/market_crash, DL 693 state file) already blocks, and R1 on the
  fills crash keeps.

**Cohorts:** HT real fills on today's stack (master per batch + B28, filters FAILED_SPIKE / NEAR_HIGH 0.7 / BURST / price cap, exit
+6 / −4 / 24 h; B28 baseline after crash guard must reproduce 19 · 74 % · +3.32 or the study stops) · post-B28 fills from the 12-10
export (booked %) · the 2025–26 HT backtest (HT_FILTER_THEORY_AUDIT BACKTEST rows, today's filters, +6/−4/24h net), all after MARKET_CRASH.

**Units:** market-wide variable → WINDOW units: zone fills in the same UTC day = one window (also report 6 h-gap episodes).
Window-clustered bootstrap (resample windows), 90 / 95 % CIs of the zone mean; shuffled null: zone labels permuted across windows,
max |Δ| over the ≤ 4 reads.

**Locked bar for R1 (Pattern-C expectancy):** zone WR < HT breakeven WR (real fills' |avg loss| / (avg win + |avg loss|); theory 40 %)
∧ zone avg < 0 with window-bootstrap P ≥ 95 % ∧ ≥ 8 distinct windows ∧ no window / pair ≥ 50 % of zone loss ∧ N ≥ 15; then 30–50 %
in-sample haircut, leave-one-out, DCR before→after at one size (0.75 × 0.24375 × 5). Fails → observe line with the frozen cut (> 80) or
refuted. Backtest is a cross-check (master over backtest); its refutation is a caveat.
