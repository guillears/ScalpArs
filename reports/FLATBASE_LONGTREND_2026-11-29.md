# Flatbase: is the coin in a longer downtrend (4h / 12h / 1D) before the pump? — 2026-11-29 (research only, no bot change)
Ask, theory, predictions: FLATBASE_LONGTREND_2026-11-29_PREREG.md. Tables: the two scripts' output and the CSV. Prior: DL 649 (14 days), FLATBASE_THEORY 11-27.
Backtest kept 545 (76 % · +1.13 · breakeven WR 68 %) · 378 setups refused by today's filters (60 % · −0.83) · real 27 kept (78 % · +1.58: master 17 · 100 %, batch 10 · 40 %) and 47 re-walked.

## Theory → result
| Idea | Backtest | Refused setups | Real kept | Verdict |
|---|---|---|---|---|
| P1 below the 1D EMA20 before the pump | 315 · 71 % · +0.40 vs 230 · 82 % · +2.14, worse in 5 / 5 full half-years | −1.60 vs −0.16 | batch 9 of 10 below (33 % · −5.16); master 14 below · 100 % | 🟡 the one lead, not proven (luck p 0.14 over 30 sign cuts, 0.09 over the 17 read before the pump, 0.33 over 205; the 230 include 11 coins without an EMA20: truly above 219 · +2.09; not monotone inside) |
| P1 12h EMA50 falling / 4h below EMA200 / 1D EMA50 | +0.63 vs +1.96 · +0.73 vs +1.70 · +0.88 vs +1.77 | −0.86 vs −0.80 · −1.41 vs −0.33 · −0.76 vs −0.95 | 24–23 of 27 in the zone (one era) | lean your way, not beyond luck (family p 0.86–1.0) |
| P1 60-day return < 0 | 374 · +0.83 vs 171 · +1.79 | opposite (−0.59 vs −1.34) | 18 · 67 % vs 9 · 100 % | weak, not replicated |
| P1 90 / 180-day, 1D stack down, dd90, lower highs | no gap (lower highs 248 · +1.21 vs +1.07) | mixed | – | no |
| P2 downtrend AND the pump broke it (entry above the 30-day high) | 91 · 86 % · **+2.65** vs 454 · +0.83 | +0.61 vs −0.90 | 6 · 83 % vs 21 · 76 % | not supported (this form is the opposite, post hoc among ~18; EMA50 form +1.20 vs +1.10; EMA200 form 36 · 67 % · −0.06 leans your way) |
| P2 peak above EMA50, entry back below | 138 · 71 % · +0.34 | −1.00 vs −0.77 | 9 · 67 % · −0.10 | weaker, not a reversal |
| P3 truly flat 30–60 days (|r30| < 10, |r60| < 15) | 81 · 68 % · **+0.10** vs 464 · +1.31 | −0.50 vs −0.89 | 0 | no consistent sign across 5 definitions (others +0.9 … +1.2) |
Best 2D cell luck p 0.35 / 0.44. Pattern-C for 'below EMA20': WR 71 % > breakeven 68 %, mean > 0 (P 0.15 negative) → fails.
Size (0.2): all DCR +0.164 %/day · DD −18.0 → block below +0.133 · −8.8 (top of random removals) → 1.5× above / 0.5× below +0.214 · −13.1 → 1.5× above +0.228 · −16.0.
HIGHER_HIGH re-read (v1 rebuild, no NEAR_BASE / FUNDING filter, funding in): skipped 102 · 66 % · −0.28 (P(mean < 0) 0.65) vs traded 1,023 · 70 % · +0.41; halves 24-H2 +2.13 · 25-H1 −2.84 · 25-H2 −2.08 · 26-H1 −0.12 · 26-H2 +1.35; DCR at 0.2 with the filter +0.099 · DD −30.8, without +0.090 · −39.7; master 3 skips (−10.1, +4.9, +4.9), batch 2 (+4.93, +4.94).

## 2D inside 'coin below its 1D EMA20' (315 backtest · 71 % · +0.40; 176 refused; 23 real: batch 9 · 33 % · −5.16, master 14 · 100 %)
scripts/FLATBASE_EMA20_2D_2026-11-29.py: 78 columns (not hour / weekday), 241 splits (best |t| 2.85 vs null 95 % 3.88, luck p 0.58) + 11,371 three-way cells (worst luck p 0.69, best 0.51): nothing beats luck. Closest: BTC 1h ADX ≥ 24.8 (+1.46 vs −0.67, 5 / 5 halves, refused reversed), a STEEPER downtrend is the better side (4h EMA200 slope < −2.2: 157 · 78 % · +1.43 vs 158 · 65 % · −0.63, 5 / 5; refused −0.01, real reversed), open interest. Real winners vs losers differ on BTC (−10.7 % vs −26.3 % off its 30-day high) and on the smoothness of the 60-day downtrend (R2 −0.09 vs −0.94): both are the two eras (master vs batch).

Notes: real kept batch = 7 re-walked + 3 booked (72 h path not ready); kept master = the FB_CONFIRM re-price of the original S4 fill (3 fills are winners only at the confirm entry: 14 · 82 % at their own fills), so the 'break' features of the real fills use an earlier entry; pre-pump features are unaffected. Steep downtrend (4h EMA200 slope < −2.2 over 3 days) inside the zone: backtest 158 · 78 % · +1.36, master 8 · 100 % · +4.95, batch 8 · 38 % · −4.53 (9 windows in the batch); mild: backtest 157 · 65 % · −0.57, master 6 · 100 %, batch 1 · −10.2. The size idea is in-sample, before the 30–50 % haircut, and mostly 2025-H2 on.
