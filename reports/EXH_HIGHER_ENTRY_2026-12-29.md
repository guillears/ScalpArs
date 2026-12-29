# EXH — sell into the bounce, above the signal price — results (2026-12-29, research only, NO change)
Pre-registration: EXH_HIGHER_ENTRY_2026-12-29_PREREG.md. Same signals, baseline and code as EXH_BREAK_ENTRY_2026-12-29.md; 40 cells.
4 h window, no fill = no trade (backtest | B28 | live | account %/day and max DD 2025-26, 2023-25):
- Today: 1,720 · 55 % · +1.03 | 40 · 62 % · +1.46 | 11 · 45 % · −0.38 | +2.71 / −57, +1.03 / −25
- +0.5 %: 1,565 · 55 % · +1.11 | 35 · 57 % · +0.95 | 10 · 50 % · +0.04 | +2.70 / −56, +0.98 / −28
- +1 %: 1,423 · 54 % · +1.08 | 34 · 59 % · +1.15 | 10 · 60 % · +1.24 | +2.55 / −56, +0.93 / −27
- +2 %: 1,154 · 52 % · +0.87 | 27 · 59 % · +1.18 | 9 · 67 % · +1.89 | +2.32 / −60, +0.63 / −30
- +3 %: 923 · 50 % · +0.66 | 23 · 57 % · +0.89 | 8 · 62 % · +1.49 | +2.15 / −58, +0.59 / −29
- Halfway to the top: 945 · 49 % · +0.63 | 20 · 55 % · +0.88 | 8 · 62 % · +1.52 | +2.12 / −66, +0.68 / −29
**Adverse selection:** at +2 % the 566 backtest signals never filled make 88 % · +4.75 today (B28 13 · 92 % · +5.09); the filled ones improve from −0.80 to +0.87, less than what is lost.
**Market order when the window ends:** best cell +0.5 % for 1 h: +0.08 per signal, family p 0.54, account 2.71 → 2.71 and 1.03 → 1.08; +1 % for 1 h: 2.71 → 2.65 and 1.03 → 1.11; B28 lower in both (+1.46 → +0.79 / +1.10). **0 of 40 pass, closed.**
The live gain comes from two trades (one BANK, BANANA).
Limits: 5m candles, stop first on a shared bar; a fill needs 0.05 % through the price.
**Correction (found after the run):** EXH_ENTRY_TIMING_2026-11-30 had already tested limits +1 / +2 / +3 % (60 min, 4 h) and entering earlier on 3,142 older-rule signals: all worse (total −14 … −61 %; earlier entries worse too). This run repeats it on today's filters and adds +0.5 %, halfway to the top and the market fallback.
The 2023-25 baseline is +1.03 here and +1.01 in EXH_BREAK_ENTRY: the same trades, but signals of the same minute were ordered differently when the 4 slots were full.
