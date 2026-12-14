# Addendum 3 to THEORY6 — ⑪ EARLY-CUT TIMING GRID (DIST · EXH) — PRE-REGISTRATION (written 2026-12-14, BEFORE any cell of this grid was computed)

Operator 12-14: "why 1 hour? why not 30 min? or 2 hours?" → "yes run the timing grid". Addendum 2 (⑩, 1 h / −2 %) was computed first and is
DISCLOSED here as one cell already seen (DIST +0.027 / fill, 7 / 7 half-years, CI −0.00 … +0.05; EXH −0.011, 3 / 6) — it stays in the family.

GRID (8 cells per sleeve, nothing else): checkpoint k ∈ {**30 min, 1 h, 2 h, 4 h**} × cut c ∈ {**−2 %, −3 %**}. Rule per cell = ⑩'s rule at k: a fill
still open at entry + k whose P&L net of entry costs at the close of the 1m bar ending at entry + k is ≤ c is closed there (booked P&L − 0.15:
taker 0.05 + 0.10 slip); else today's exit. Paths = the Addendum 1 walker (scripts/THEORY6_ADD1_2026-12-14.py, same 1m data, same today's exit),
re-run with these checkpoints into reports/THEORY6_GRID_2026-12-14_data/ (the ADD1 outputs stay untouched).
MULTIPLE TESTING: 8 cells per sleeve → the CI leg uses a two-sided 99.375 % day-block interval (Bonferroni 0.05 / 8), 4,000 draws, seed 14.
PASS (per cell, backtest decides): Δ/fill > 0 with the 99.375 % CI above 0 · better in ≥ 4 / 7 (DIST) or ≥ 4 / 6 (EXH) half-years · DCR not
lower and max DD not worse · the "without the best 5 %" leg is replaced, BEFORE seeing it, by "Σ Δ without the best 5 % OF THE CUT FILLS > 0"
(the THEORY6 leg removes the top 5 % of ALL fills, which for a rule acting on ≈ 2 % of fills deletes every saved fill by construction —
disclosed change, reason stated). Real fills (B30 batch, in-sample) shown first, Δ ≥ 0 required. Several passing cells → the operator sees all;
the pick is the cell with the highest backtest DCR, haircut 30–50 %, OBSERVE line first.

## Addendum 3b — PAIR-NORMALISED cut (operator 12-14, written BEFORE any backtest cell of the grid was computed; the B30 batch cells of the
fixed-% grid had been printed — disclosed)
Operator: "it depends on time? or a pair variable we are not checking correctly? that's the point too". A fixed −2 % is past the stop on a calm coin
and noise on a wild one; DIST / EXH stops are ATR-scaled (min(1.5 × ATR15, 6 %)). Second family, same rule otherwise: cut when P&L at k ≤
**−f × the fill's own stop distance** (sl %, the fill's stamped / walked stop), f ∈ {**0.50, 0.75**}, k ∈ {30 min, 1 h, 2 h, 4 h} → 8 more cells per
sleeve; the Bonferroni divisor becomes 16 (two-sided 99.6875 % CI for every cell, fixed-% cells included). Same pass legs.
