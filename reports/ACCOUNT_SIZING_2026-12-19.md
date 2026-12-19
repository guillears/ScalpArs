# Whole-account sizing with the DIST trail at HT size (2026-12-19)

Pre-registration: `reports/ACCOUNT_SIZING_2026-12-19_PREREG.md` (unchanged). Code: `scripts/ACCOUNT_SIZING_2026-12-19.py`. K = one multiplier on EVERY sleeve's size; 'at −20 %' = the largest K whose worst day stays ≥ −20 % of the account.

## ① Backtest book 2025-02-03 → 2026-11-13 (HT · WILLY · ENCORE · EXH 1386 · DIST 1091; live 4-position book)

| option | %/day @ listed sizes | max DD | worst day | K at worst day −20 % | %/day at K | max DD at K |
|---|---|---|---|---|---|---|
| A today (DL 792): EXH TP 7 · 0.5 × 5× | +3.28 | -54.4 % | -33.0 % | 0.6 | +2.23 | -34.7 % |
| B: EXH TP 5 · 0.5 × 5× | +2.96 | -58.9 % | -33.0 % | 0.6 | +2.02 | -38.8 % |
| C: EXH TP 7 · 0.75 × 5× | +3.82 | -54.4 % | -38.9 % | 0.5 | +2.24 | -28.7 % |
| D: EXH TP 5 · 0.75 × 5× | +3.37 | -59.7 % | -38.9 % | 0.5 | +1.99 | -33.3 % |
| E: EXH TP 7 · 0.25 × 5× (half) | +2.66 | -56.3 % | -27.0 % | 0.7 | +2.06 | -42.5 % |
| F before DL 792: EXH TP 7 · DIST Exit B 0.5 × 5× | +2.87 | -64.4 % | -33.1 % | 0.6 | +1.98 | -43.0 % |

Option A — worst 5 book days (account %, by sleeve): 2025-12-19 -33.0 (HT -12.0, EXH -11.9, ENCORE -9.2, DIST +0.1) · 2025-05-30 -28.2 (ENCORE -18.4, EXH -13.3, WILLY +3.5) · 2026-10-03 -24.6 (DIST -14.2, WILLY -7.5, EXH -2.9) · 2026-09-25 -24.0 (EXH -17.8, ENCORE -6.7, DIST +0.4) · 2026-07-10 -23.0 (EXH -12.3, HT -12.0, DIST +0.1, WILLY +1.2)

## ② Current batch book 11-18 → 12-19 on today's filters (in-sample; never decides alone)

| option | %/day @ listed sizes | max DD | worst day | K at worst day −20 % | %/day at K | max DD at K |
|---|---|---|---|---|---|---|
| A today (DL 792): EXH TP 7 · 0.5 × 5× | +7.17 | -20.4 % | -20.4 % | 0.95 | +6.85 | -19.4 % |
| B: EXH TP 5 · 0.5 × 5× | +7.10 | -13.6 % | -13.6 % | 1.45 | +9.89 | -19.8 % |
| C: EXH TP 7 · 0.75 × 5× | +7.72 | -23.8 % | -23.8 % | 0.8 | +6.31 | -19.1 % |
| D: EXH TP 5 · 0.75 × 5× | +7.65 | -13.6 % | -13.6 % | 1.45 | +10.66 | -19.8 % |
| E: EXH TP 7 · 0.25 × 5× (half) | +6.57 | -17.0 % | -17.0 % | 1.15 | +7.44 | -19.6 % |
| F before DL 792: EXH TP 7 · DIST Exit B 0.5 × 5× | +6.29 | -24.3 % | -24.3 % | 0.8 | +5.16 | -19.4 % |

## Decision (pre-registered rule: highest backtest %/day at its −20 % K; within 0.05 = tie → smaller max DD)

Best %/day at K: C: EXH TP 7 · 0.75 × 5× (+2.24 at K 0.5) · ties within 0.05: A today (DL 792): EXH TP 7 · 0.5 × 5×, C: EXH TP 7 · 0.75 × 5× → **C: EXH TP 7 · 0.75 × 5×** at K 0.5 (+2.24 %/day, max DD -28.7 %)
