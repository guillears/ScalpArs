# EXH: the DIST "too hot + small red candle" rule — results (2026-12-25, research only, NO change)
Pre-registration: EXH_HOT_SMALL_2026-12-25_PREREG.md. Today's EXH rules incl. DL 832, today's exit, real funding, X 0.609. Backtest 2024-06 → 2026-11 1,220 fills, unseen 2020-09 → 2024-05 790, B28 50, live 3 of the 5 real trades (DL 832 skips the other 2). 1h RSI parity with the bot's DIST stamps ≤ 0.1.

| Blocked group | Backtest | Unseen | B28 | Live |
|---|---|---|---|---|
| P1 1h RSI ≥ 95, candle < 3 % | 8 · 62 % · +1.39 | 3 · −0.30 | 0 | 0 |
| P2 1h RSI ≥ 95 | 23 · 74 % · +2.52 | 5 · −0.12 | 0 | 0 |
| P3 candle < 3 % | 630 · 56 % · +1.23 | 579 · 46 % · +0.48 | 21 · 71 % · +2.69 | 2 · −4.35 |
| P4 1h RSI ≥ 90, candle < 1 ATR | 55 · 73 % · +2.65 | 25 · 36 % · −0.60 | 2 · +5.93 | 0 |
| all fills | 57 % · +1.15 | 47 % · +0.48 | 62 % · +1.31 | 33 % · −0.92 |

%/day before → after: P1 +0.875 → +0.868 | +0.134 → +0.135 | B28 and live unchanged. P2 → +0.838 | +0.135. P3 → +0.387 | +0.036 | B28 +1.136 → +0.124 | live −0.454 → +0.893 (2 trades). P4 → +0.779 | +0.141 | B28 → +0.918.
- **All 4 cells FAIL.** Grid 6 × 9: worst cell luck p 0.07 (1h RSI ≥ 80, candle < 1 %: 31 · −1.33) and it reverses on the unseen years (40 · +0.94).
- **Exhaustive:** 15 new variables, 2,173 cells (1D + 2D with 29 stored variables): best |t| 3.27 vs bar 4.09, luck p 0.58; 1D alone p 0.80.
- **Blind spots:** the unseen set has no open interest, long / short ratios or BTC trend; 5 stored variables < 60 % covered; order book has no history before 2026-11-19; B28 and live are small.
