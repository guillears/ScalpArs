# DIST momentum trail at HT size — whole-account before → after — PRE-REGISTRATION (2026-12-19)

**Ask (operator, 12-19):** "Best option seems Momentum trail + HT sizing ! run the current batch before and after please, and the backtest".

**Disclosure:** this candidate was framed AFTER seeing the DIST-alone results (SHORT_WILLY_EXIT_2026-12-19 + the equal-risk table: backtest at X 1.46 trail +0.67 %/day · DD −37 % vs today +0.67 · −56.5 %). The whole-account test below is new: the combined book (DIST, EXH and HT stop on the same days), the batch book, and capacity. Selection risk → 30–50 % haircut on any gain.

## Change tested (frozen)
- **BEFORE:** today's config. Every active sleeve at today's size; DIST today's exit (TP min(20 × ATR, 10 %) · own stop ≤ 6 % · 24 h) at 0.5 × 5× (X 0.61).
- **AFTER:** DIST exit = momentum-long trail (own stop; no fixed TP; arms when the best net ≥ +0.40 %; line = max(best − 1 × ATR5m, +0.10); 24 h) at **0.75 × 8× (X 1.4625, HT's size)**.
- Nothing else changes.

## Data
- **Batch:** 11-18 → 12-19 on today's filters (B30 today_stack + later fills). DIST walks = SHORT_WILLY_EXIT batch walks, real 1m path. Other sleeves booked / re-priced as in DL 790.
- **Backtest combined book:** 2025-02-03 → 2026-11-13, DL 784's sleeve files (HT crash-guarded, WILLY, EXH, ENCORE).
  - DIST = the 1m-walked today's-stack fills (SHORT_WILLY_EXIT bt_DIST: today's exit and the trail on the same paths, real exit times; DL 784 assumed a 12 h close).
  - Read uncapped AND through the live 4-position book.
- **Capacity:** DIST batch fills' stamped book depth (`entry_depth_fillable_usd` / `entry_depth_exit_fillable_usd`) vs the HT-size notional at a $6k, $10k and $20k account.

## Verdict bar (all on the whole account)
1. Backtest book (4-position) %/day AFTER ≥ BEFORE.
2. Max DD AFTER not deeper.
3. Worst day AFTER ≥ −20 % or not worse than BEFORE.
4. The same three on the uncapped book.
5. DIST %/day at equal worst day (−20 %) after ≥ before in ≥ 4 of 7 half-years.
6. Batch book AFTER ≥ BEFORE (in-sample, shown, never decisive alone).
7. Capacity: ≥ 80 % of DIST fills fillable at the full HT-size notional at a $10k account.

**Pass all** → SHIP CANDIDATE (the operator decides; it would be a declared override in PAPER with a priced revert gate on fresh fills). **Otherwise** → NO CHANGE, with the reason.
