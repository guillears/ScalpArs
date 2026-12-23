# HT_DEEP_GAP 2026-12-23 — did spot run ahead, or did futures flush? → FAIL, NO CHANGE, no observe line

Pre-registration: reports/HT_DEEP_GAP_2026-12-23_PREREG.md · script scripts/HT_DEEP_GAP_2026-12-23.py · tables reports/HT_DEEP_GAP_2026-12-23_raw.md.

**Question:** DIAUSDT HT (live 12-23, −3.04 %) was bought with futures 30 % under spot. Should HT skip coins whose spot price ran ahead of futures?
**New vs DL 804:** the pooled ≤ −1 % gap was already tested (52 · 40 % · −0.02). This study splits those 52 by what made the gap.

**Theory:** a FLUSH gap should snap back (good long); a SPOT-LED gap should close by spot falling (bad long).

**Result:** the theory's trade prediction is wrong on past fills.

| set | FLUSH | SPOT-LED (to block) | HT %/day before → after blocking |
|---|---|---|---|
| Master | 0 | 2 · 50 % · +0.95 | +5.42 → +5.23 |
| Current batch | 0 | 6 · 83 % · +4.32 | +2.83 → +1.74 |
| Backtest 2025 | 3 · 33 % · −0.73 | 13 · 15 % · −2.55 | +0.05 → +0.21 |
| Backtest 2026 | 4 · 0 % · −4.10 | 24 · 50 % · +0.95 | −0.25 → −0.32 |
| All | 7 · 14 % · −2.66 | 45 · 44 % · +0.39 | – |

- Bar: WR 44 % vs breakeven 40.7 % FAIL · P(avg < 0) 0.316 FAIL · 2026 and real positive FAIL · vs FLUSH shuffle p 0.94 (opposite sign).
- T2 (spot already turned down): 42 · 43 % · +0.23, P 0.395 → FAIL, same shape.
- Mechanism half right: in the next hour spot falls more (median −2.6 %) than futures (−1.3 %) and the gap closes 1.1 pts, but that does not make the long lose.
- FLUSH is 7 fills: noise, no conclusion.

**Not testable:** gaps deeper than 10 %: 3 fills of 381, none real. DIA (−30 %, spot +238 % and futures +137 % over the 12 bars before) is outside the history.
**Blind spots:** refused HT setups not priced; why the gap persists (borrow, withdrawals) not in our data; premium read lags 0–5 min.
**Verdict:** NO CHANGE. Re-open only when there are ≥ 8 HT fills with a gap ≤ −10 % (`entry_ht_premium_pct` is already stamped on every fill).
