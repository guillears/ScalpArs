# Short ENCORE after a losing EXH (2026-12-29, research only, no bot change)
Pre-registration: reports/SHORT_ENCORE_AFTER_LOSS_2026-12-29_PREREG.md. Averages are net % per trade.

- **Today's collapse rule after a stop** (5m close 10 % under the EXH entry within 24 h, flat base, BTC ≤ 0 % over 4 h): backtest 29 · 52 % · −0.10; B28 2 · 50 % · −0.10; live 1 · +10 (BANK, already taken by the after-a-win rule). FAIL. The 6 % level reads 57 · 63 % · +2.43, but its neighbours 4 % and 8 % read +0.66 and −1.06; family luck 0.54.
- **Under the entry X hours after the stop** (operator), +10 / −10 / 5 days, no other condition: 1 h +0.73 · 2 h +0.75 · 4 h 254 · 57 % · +0.95 · 6 h +0.74 · 12 h +0.29 · 24 h +0.30. 4 h by period: 2020–23 −0.15, 2023–24 +0.31, 2025–26 +1.66; B28 6 · 67 % · +3.11, live 3 · 67 % · +0.32. Whole account 4 h: 2025-26 +2.90 → +3.02 %/day, max DD −53 → −59; 2023-25 +1.16 → +1.09, max DD −25 → −29.
- **Stayed under the entry X hours in a row:** 0.5 h +0.58 · 1 h +0.57 · 2 h +0.49 · 4 h −0.23 · 6 h +0.30 · 12 h +0.48.
- With BTC ≤ 0 %, a flat base, or both: no steady improvement. With EXH's +6 / −6 / 24 h exit: about zero or negative.
- Best of the 96 cells: luck 0.77. **Verdict: FAIL, NO CHANGE.**
Limits: 5m bars, stop first inside a bar; B28 / live funding is modelled; 1m confirmation not run because nothing passed.
