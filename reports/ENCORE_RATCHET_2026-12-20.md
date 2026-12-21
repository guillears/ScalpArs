# ENCORE — trail line that never falls, on today's exit (2026-12-20) — FAIL, NO CHANGE

PREREG: ENCORE_RATCHET_2026-12-20_PREREG.md (frozen before numbers) · script: scripts/ENCORE_RATCHET_2026-12-20.py · raw: ENCORE_RATCHET_2026-12-20_raw.md.

**Question (operator, INIT ENCORE 12-20):** the 🏃 trail line (best − 5 × ATR(1h)) can drop when ATR grows — should it never drop?
**Prior:** DL 689 (12-03) tested it before the buyers-fade exit was armed: 2025–26 +0.48 / fill, 2021–24 −1.25 → fail. NEW here: today's exit (fade @30 armed) + the DL 693 crash guard + the real fills since 12-03.
**Method:** 710 backtest re-buys re-walked on 1m (parity 0.0000 with the 12-18 exit search), live-rule gates (R ≥ 1, CHURN skip) → 164, crash guard −7 → 157; one position per coin; DCR at today's size 0.75 × 5×.

| exit | era | N | WR | avg % | w/o best 3 | DCR %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|---|
| today | 2025–26 | 106 | 37 % | +12.27 | +6.88 | +0.986 | −53.5 | −18.5 |
| never-lower | 2025–26 | 107 | 36 % | +12.39 | +7.05 | +1.007 | −53.0 | −18.5 |
| today | 2021–24 (unseen) | 45 | 51 % | +6.69 | +3.03 | +0.199 | −37.6 | −9.4 |
| never-lower | 2021–24 (unseen) | 45 | 51 % | +6.37 | +3.05 | +0.191 | −32.3 | −9.2 |

Paired on the same trades: 2025 −0.15 · 2026 +0.98 · 2021–24 −0.32 per fill; without the 3 best changes −0.15 / −0.59; luck P(Δ ≤ 0) 0.75; giants kept 96 %.
**Where it acts:** it never touches the fade / time exits (those sell first). It helps stopped trades a little (+6 per era) and trailed trades in 2025–26 (+28 Σ on 36), but costs trailed trades in 2021–24 (−21 Σ on 22) — the ATR jump before a higher high (theory case b).
**Real fills (6 closed, information only):** the line would have changed nothing (all stops / fade / INIT's trail identical). RIVER 12-02 booked +6 vs +50.5 on today's exit = the fade exit armed after it (DL 689), not the trail.
**Verdict (frozen rule): FAIL** — loses in 2025 and 2021–24, negative without its best trades, luck p 0.75. The falling line stays (by design, DL 677 / 689). The fade exit took about a third of what a never-lower line could save: 2025–26 paired DL 689 +0.48 → now +0.32 per fill, without the 3 best +0.01 → −0.15; the unseen 2021–24 still loses.
**Caveat:** the crash-guard list (12-09 study) holds the 7 crash entries of that study's one-per-coin book; a crash-state row that was hidden behind an open position there could surface here (≈ 0–2 rows, verdict-independent).
