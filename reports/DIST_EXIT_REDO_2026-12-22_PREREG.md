# DIST exit study REDONE on a tick-true model — PRE-REGISTRATION (2026-12-22, before any outcome of this grid)

**Ask (operator, 12-22):** "re do the exit study analisis for Dist Shorts then !" — after the DL 792 trail was shown to rest on a 1m replica that missed same-minute arm + sell (ticks −0.35 / fill vs replica +0.65).

**Prior:** DL 603 · 728 · 752 · 753 (exit line closed) · 791 / 792 · DIST_FIXED_TP · 806. Fixed-TP walks were stop-first (pessimistic) and stand; every trail / lock / BE walk was optimistic. **New:** one engine for all families, validated on ticks; each exit frees the coin at its own exit (re-entries).
**Known (disclosed):** TP 10 / 7 / 6 and the live trail on both sets (DIST_REENTRY 12-22). Everything else is unseen on this model.

**Theory:** DIST shorts a pump that top traders are leaving. The payoff is a fast collapse or a squeeze; coins move 3–8 % per 5m bar, so any line closer than ≈ one bar's range is hit by noise. Expect wide fixed targets > tight trails; locks / BE to cut drawdown but cost more in winners.

**Cells (frozen, 27 + today's trail):** own stop S = min(1.5 × ATR15, 6), 24 h unless stated.
- TP 4 · 5 · 6 · 7 · 8 · **10 (reference)** · 12 · 15 · 20 · none
- TP 10 with stop: min(1 × ATR, 4) · fixed 4 · fixed 8 · min(2 × ATR, 8)
- TP 10 + BE (+0.10 net) after +3 · +5 · lock +2 after +5 · lock +4 after +7
- no TP, trail: arm 5 / give back 3 · arm 7 / 4 · arm 10 / 5 · arm 5 / 2 × ATR5m · arm 10 / 1 × ATR5m
- TP 10 with max hold 4 h · 12 h
- WILLY exit (TP 1.25, −4, +0.25 from 30 min, 90 min) · today's trail

**Data:** backtest = 1,563 DIST signals (1m, low-then-high worst order for lines raised inside a bar, stop first; costs as before; no funding) · batch = the kept fills on real ticks.
**Model check:** batch on ticks vs the same ticks as 1m bars, per cell.
**Reads:** fills, WR, avg, %/day · max DD · worst day at 0.5 × 5×; %/day at the size where max DD = −40 % (equal drawdown); half-years; DESIGN (< 2026) vs HOLDOUT (2026).
**A cell replaces TP 10 only if, in the backtest, ALL:** (1) %/day at equal DD higher in DESIGN and in HOLDOUT; (2) higher in ≥ 5 of 7 half-years on avg × size-free Σ per day (its Σ % ≥ TP 10's) OR max DD at 0.5 × 5× better by ≥ 25 % with ≥ 85 % of TP 10's %/day; (3) day-paired bootstrap of the Σ % difference not below 0 at Bonferroni level for the return route; and (4) the batch on ticks does not contradict it (Σ > 0). Otherwise TP 10 / own stop. Operator decides.
