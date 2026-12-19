# DIST momentum trail at HT size — whole account, before → after (2026-12-19)

Pre-registration: `reports/DIST_TRAIL_HT_2026-12-19_PREREG.md` (unchanged). Code: `scripts/DIST_TRAIL_HT_2026-12-19.py`. BEFORE = today's config · AFTER = DIST exit = momentum trail (arm +0.40 → best − 1 × ATR5m, floor +0.10, own stop, 24 h) at 0.75 × 8× (X 1.46). Daily compound over every calendar day; $ compounded from $5,000.

Batch DIST fills 27 · with a trail walk 27

## ① Current batch 11-18 → 12-19 on today's filters (whole account, compounded from $5,000)

| book | %/day | max DD | worst day | $5,000 → |
|---|---|---|---|---|
| BEFORE (today's config) | +6.237 | -23.8 % | -23.8 % | $34,660 |
| AFTER (DIST trail at HT size) | +7.114 | -19.9 % | -19.9 % | $45,085 |
| DIST alone · before (today's exit, 0.61) | +0.019 | -17.1 % | -7.4 % | $5,031 |
| DIST alone · after (trail, 1.46) | +0.781 | -8.6 % | -8.6 % | $6,413 |

12-19 (today) account day: before -23.8 % → after -19.9 %
worst 4 BEFORE days → AFTER: 12-19 -23.8 → -19.9 · 11-25 -11.2 → -7.4 · 12-08 -8.1 → -4.3 · 11-18 -6.0 → -6.0

## ② Backtest combined book 2025-02-03 → 2026-11-13 (HT · WILLY · EXH · ENCORE · DIST; DIST 1091 fills on 1m paths)

| book | %/day | max DD | worst day | $5,000 → |
|---|---|---|---|---|
| BEFORE · uncapped (every fill) | +2.823 | -70.6 % | -36.1 % | $351,174,541,541 |
| BEFORE · live 4-position book | +2.781 | -64.3 % | -36.1 % | $268,864,925,315 |
| AFTER · uncapped (every fill) | +3.174 | -55.2 % | -36.0 % | $3,198,219,424,739 |
| AFTER · live 4-position book | +3.211 | -55.2 % | -36.0 % | $4,039,755,416,541 |
BEFORE: DIST fills kept in the 4-position book 1073 of 1091 · share of book fills 30 %
AFTER: DIST fills kept in the 4-position book 1083 of 1091 · share of book fills 30 %

## ③ DIST alone per half-year — %/day at the size that keeps that half-year's worst day ≥ −20 % (before vs after)

| half-year | fills | today: X · %/day | trail: X · %/day |
|---|---|---|---|
| 2023-H2 | 94 | 1.60 · +2.028 | 3.00 · +0.846 |
| 2024-H1 | 139 | 0.85 · +0.195 | 3.00 · -0.494 |
| 2024-H2 | 142 | 0.70 · +0.334 | 1.85 · +0.125 |
| 2025-H1 | 175 | 0.60 · +0.489 | 3.00 · +1.187 |
| 2025-H2 | 437 | 0.55 · +0.845 | 1.55 · +1.884 |
| 2026-H1 | 272 | 0.55 · +0.606 | 1.75 · +0.697 |
| 2026-H2 | 230 | 0.80 · +1.952 | 1.55 · +1.521 |
trail ≥ today at equal worst day in 3 of 7 half-years

## ④ Capacity — DIST fills' stamped book depth (min of entry / exit side) vs the HT-size notional

- account $6,000: notional $8,775 · fillable in full on 52 % of 31 fills (median fillable $8,891)
- account $10,000: notional $14,625 · fillable in full on 19 % of 31 fills (median fillable $8,891)
- account $20,000: notional $29,250 · fillable in full on 3 % of 31 fills (median fillable $8,891)
- account $35,000: notional $51,188 · fillable in full on 0 % of 31 fills (median fillable $8,891)

## Verdict legs
book_dcr ✓ · book_dd ✓ · book_worst ✓ · unc_all ✓ · halfyears ✗ · capacity10k ✗

**NOT A SHIP CANDIDATE on the pre-registered bar**

## What it means
- **The whole account improves in both reads.**
  - Batch +6.24 → +7.11 %/day; max DD / worst day −23.8 → −19.9 % (today's −23.8 % day becomes −19.9 %).
  - Backtest 4-position book +2.78 → +3.21 %/day; max DD −64 → −55 %.
  - The backtest book's worst day stays −36 % either way (it is not a DIST day). The combined book is over the −20 % budget before and after, as DL 784 found.
- **It fails two pre-registered legs:**
  - **Half-years.** At equal worst day the trail beats today's exit in only 3 of 7 half-years (wins 2025-H1 / H2 and 2026-H1; loses 2023-H2, 2024-H1 / H2 and 2026-H2). The gain is 2025–26, not every period.
  - **Capacity.** At HT size the DIST position is 1.46 × the account. The stamped book depth (min of entry / exit side, median $8.9k) fills that in full on 52 % of DIST fills at a $6k account, 19 % at $10k, 3 % at $20k and 0 % at $35k. Above ≈ $6k the depth guard would shrink most DIST entries, so "HT size" is mostly not reachable. The batch's $45k ending (and the backtest's compounding) assume full fills.
- **Haircut:** the candidate was framed after seeing DIST-alone results → treat the gain with a 30–50 % haircut.

## Verdict
**NOT A SHIP CANDIDATE on the pre-registered bar** (half-years 3 / 7, capacity 19 % at $10k). The risk improvement on the whole account is real in both reads. Shipping it anyway would be a declared override, with the depth guard capping the size and a priced revert gate on fresh DIST fills; that is the operator's decision.
