# DIST_EXIT_REVIEW 2026-12-22 — the DL 792 trail vs Exit B vs WILLY's exit · KAT 12-21 · KAT1 vs KAT2 entry → NO CHANGE (keep the trail, its gate decides)

Script scripts/DIST_EXIT_REVIEW_2026-12-22.py · raw reports/DIST_EXIT_REVIEW_2026-12-22_raw.md · backtest side: reports/DIST_EMA_REBUILD_2026-12-22.md.

## Question
Operator 12-22, two KATUSDT DIST trail exits at +0.06 % / +0.08 %: "Explain me what is this joke … Review in detail the exit strategy for DIST, to
evaluate wether we should rollback, or make any change … why not Willy exit for example? or previous Dist exit" · "how would KATUSDT ended on the
first trade with previous exit?" · "evaluate entry conditions of first trade and second trade … then with those difference evaluate all winners vs loosers".

## Prior (re-used, not repeated)
DL 791 (WILLY exit / runner / momentum trail on EXH + DIST, backtest 0 / 8 cells) · DL 792 (trail + HT size shipped as a declared override; frozen
revert gate scout_dist_trail_792, 20 trail fills on 8 days) · DIST_WL 12-19 (106 variables, every 2D pair, 0 beat the null) · DL 645 / 647 (DIST ATR trail).

## 1 · Why +0.06 / +0.08 — on DIST the trail is a lock at +0.10
The trail exits at max(best − 1 × entry ATR, +0.10). DIST coins' entry ATR is ≈ 4 % (median 3.95 %, quartiles 2.90 … 4.36) — far above the best gain
of most trades — so the line is the +0.10 floor: once a DIST trade touches +0.40 it is sold if it comes back to +0.10. 19 of 29 trades exited there.
The "1 × ATR" distance was taken from momentum longs (ATR ≈ 0.5–1 %) and means nothing at DIST's volatility.

## 2 · The exits on the same 29 kept fills (11-19 → 12-21; DIST has no master history — the sleeve began 11-18)
| exit | size | %/fill | WR | %/day | max DD | worst day |
|---|---|---|---|---|---|---|
| Exit B (TP 10 / own stop) | 0.5 × 5× | +0.90 | 41 % | +0.38 | −17.1 % | −7.4 % |
| Exit B | 0.75 × 8× | +0.90 | 41 % | +0.58 | −38.7 % | −17.8 % |
| **trail (today; 1m replica)** | 0.75 × 8× | +0.73 | 90 % | **+0.77** | **−8.6 %** | −8.6 % |
| WILLY exit | 0.75 × 8× | −0.02 | 76 % | −0.06 | −17.8 % | −5.9 % |
Without the two KAT fills (the 27 of the 12-19 decision): Exit B +0.23 / +0.03 %/day (0.5 × 5×) vs trail +0.78 / +0.76. %/day / DD by each fill's CLOSE day.
The trail column is a 1m replica (27 of 29 fills never ran it live): the 2 live trail fills booked +0.075 / +0.057 where the replica books +0.10 → floor exits
are ≈ 0.03–0.04 %/fill rosier than live (19 floor exits). The 7 fills after 12-14 are kept as the live engine took them (DL 651 already armed live). Backtest (DL 791 / 792):
Exit B +1.07 vs trail +0.47 per fill; at an equal −20 % worst day the trail +0.70 vs +0.62 %/day (3 / 7 half-years). WILLY's exit is worst everywhere.

## 3 · KATUSDT 12-21 on Exit B
- KAT1 (14:00, entry 0.0029158): price first rose +5.39 % against the short — **0.06 % short of its +5.45 % stop** — then hit the −10 % TP at 15:05 → +9.93
  (a coin flip that landed well; one more tick = −5.6 %). Trail: +0.08 after 23 s.
- KAT2 (14:15, entry 0.0027831): worst move against +1.72 %, TP at 16:20 → +9.93 (clean). Trail: +0.06 after 4 min.
- One coin, one window = one observation.

## 4 · KAT1 vs KAT2 at entry, and across every DIST fill
KAT1 shorted a coin still rising: price 6.05 % above EMA13 and above EMA5, RSI 79, ADX rising, buyers dominant. KAT2 shorted after the turn: price at
EMA13, 2.2 % under EMA5, RSI 60, ADX falling. On the 29 real fills the KAT1 profile won MORE (above EMA13 18 · 50 % · +2.07 vs 11 · 27 % · −1.03;
RSI ≥ 70 5 · 80 % · +6.79). The backtest rebuild (1,472 fills; EMA13 / EMA5 stamp sign parity 100 %, ADX Δ 94 %) says the opposite — Q1 (already
turned) best +2.02, Q5 (most stretched) worst +0.27, middle flat → the real split is noise at N 29. Pooled no band loses, BUT in 2026 the stretched
cohorts do: KAT1 profile (above EMA5 ∧ ADX rising) 94 fills · 30 % WR · −0.89 %/fill on 86 days (below DIST breakeven ≈ 36 %), Q5 124 · −0.25. That
direction was NOT pre-registered (the frozen one, "above = better", was refuted) → a candidate for a frozen observe line / expectancy-bar run, not a filter.

## Verdict
NO CHANGE. Keep the DIST trail; its frozen revert gate (20 trail fills on 8 days, booked vs the Exit B walk) decides. A rollback = Exit B AND size back
to 0.5 × 5× (+0.38 vs +0.77 %/day here). Any trail redesign with a distance that sits above the floor needs its own pre-registration after a prior-study
check (DL 645 / 647 refuted DIST trails). Entry lead for the operator: the 2026 stretched-entry cohort (KAT1 profile) — pre-register before any test.
