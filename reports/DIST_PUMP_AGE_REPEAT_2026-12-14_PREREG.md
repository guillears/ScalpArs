# DIST — pump age at entry + first vs repeat signal on the same pump — PRE-REGISTRATION (2026-12-14, written before any outcome)

Operator 12-14: "focus on theory first, which filters make really sense for this trade?" → "yes run both, theory first". Research only, no bot / config change.

## Theory
DISTRIBUTION_SHORT shorts a pumped FRENZY coin on a huge red 15m candle (VSW15, 1h RSI ≥ 74.07, top traders cutting). It wins when the candle is real
distribution: holders leave, late longs are trapped and forced out. It loses when the candle is a flush whose selling is already used up.
- **H1 — pump age.** A breakdown soon after the pump is fresh distribution (the trapped longs are still in) → better. A breakdown long after the
  pump hits a coin that has already deflated / been re-accumulated → weaker. Predicted: LATE (> 24 h after the spike) is the worse side.
- **H2 — first vs repeat.** The first DIST signal on a pump catches the trapped longs; a repeat signal on the same pump comes after they were
  already flushed by the first → weaker. Predicted: REPEAT (attempt ≥ 2 on the same spike) is the worse side.

## Data
- Backtest: the 1,493 fills kept on today's stack (reports/TP4_EXH_DIST_2026-12-12_data/dist_backtest.csv, `net` = Exit B at today's costs),
  joined on (pair, entry_ms) to reports/DIST_WL_2026-11-18_trades.csv.gz (`hrs_since_spike`, `spike_ms`).
- Attempt number = the rank by entry_ms among ALL DIST L1 signal rows of that (pair, spike_ms) in the trades file (blocked ones count: the
  market saw the earlier red candle whether or not we traded it).
- Real: the 21 batch fills kept on today's stack (11-18 → 12-14), age = `entry_frenzy_hours` (hours since the FRENZY spike);
  attempt = rank among the batch's DIST fills on the same pair with the same `entry_frenzy_spike_at`. Coverage stated; unscored ≠ rest.

## Cuts (round, fixed now)
- H1: age < 6 h · 6–24 h · > 24 h (three buckets); the tested zone = > 24 h vs ≤ 24 h. Sensitivity (reported, not decisive): > 12 h, > 48 h.
- H2: attempt 1 vs ≥ 2.

## Pass bar (expectancy filter bar, CLAUDE.md, at one size)
The predicted-worse zone must: ① WR below the sleeve breakeven WR (computed on the kept backtest) · ② avg < 0 with ≥ 95 % confidence by a
day-block bootstrap (4,000) · ③ ≥ 8 distinct days, no single day / pair ≥ 50 % of the zone loss · ④ N ≥ 15 · plus: same sign DESIGN
(< 2025-07-01) and HOLDOUT, and worse than the rest in ≥ 2 / 3 of the half-years that hold ≥ 10 zone fills. A zone that is worse but still
profitable fails the filter bar → at most size information (no filter). Two hypotheses → Bonferroni (two-sided 97.5 % per test).
Then: before → after (block the zone) — backtest total %, DCR at one size X 0.609, max DD, per half-year; batch total and DCR (11-18 → 12-14).
The batch alone never passes or fails a hypothesis (N too small); it is shown.
