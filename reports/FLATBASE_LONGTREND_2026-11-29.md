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

## 2D keep-rules (EMA20 side × quiet base) and the 3D inside 'below the EMA20 ∧ noisy base'
scripts/FLATBASE_EMA20_QUIET_2D_2026-11-29.py · scripts/FLATBASE_3D_2026-11-30.py. Quiet = std of the last 14 daily log returns before the pump ≤ 3.732 % (correlation 0.67 with the bot's own base-volatility stamp on 5m closes — a first read, not the observe line's measure).
| Zone | Backtest | Refused | Master | Batch |
|---|---|---|---|---|
| above ∧ quiet | 88 · 84 % · +2.65 | +0.30 | 1 · 100 % | 1 · 100 % |
| above ∧ noisy | 131 · 79 % · +1.72 | −0.42 | 2 · 100 % | 0 |
| below ∧ quiet | 137 · 73 % · +0.55 | −1.25 | 5 · 100 % | 2 · 50 % |
| below ∧ noisy | 178 · 70 % · +0.28 | −1.78 | 9 · 100 % | 7 · 29 % · −5.88 |

| Keep only… (size 0.2; DCR %/day · max DD) | Backtest 545 | Master 17 | Batch 10 |
|---|---|---|---|
| today | +0.164 · −18.0 | 17 · +0.786 | 10 · −0.855 |
| above EMA20 | 219 · +0.124 · −8.8 | 3 · +0.138 | 1 · +0.100 |
| above OR quiet | 356 · +0.142 · −11.2 | 8 · +0.369 | 3 · 67 % · −0.007 |
| above OR big pump ÷ noise | 377 · +0.155 · −12.7 | 11 · +0.508 | 6 · −0.324 |
| not (below ∧ mild downtrend) | 388 · +0.191 · −9.2 | 11 · +0.508 | 9 · −0.646 |
| not (below ∧ small pump ÷ noise) | 388 · +0.165 · −11.7 | 11 · +0.508 | 6 · −0.324 |
No rule wins on all three; every one gives up master winners. Master is 17 / 17 winners, so any block loses there by construction; 11 unscored trades (no EMA20; 91 % · +3.13) are kept by the 'not (…)' rules and dropped by 'above OR …' (the 367 vs 356, 388 vs 377 gap). Does the second variable add anything beyond the EMA20 side (labels shuffled inside half-year × side)? quiet base p 0.31–0.57 · pump ÷ noise 0.19–0.36 · quiet ∧ big pump 0.50 = no; steep / mild 0.001–0.01 but it was picked from DL 671's 241 splits (luck p 0.58). Quiet cut 3.732 here = 41 % of trades (the bot's own measure: 33 %). Backtest days are entry days, real ones close days. 'Above OR steep' +0.181 · −9.5 (master 11 · +0.508, batch 9 · −0.646).

**3D** (49 variables both sides have; real 16 = master 9 · 100 %, batch 7 · 29 %): the real winners differ from the losers on BTC (30-day drawdown AUC 0.92, 30-day return 0.90) and on the smoothness / steepness of the 60-day slide (0.84 / 0.82). The same four tell master from batch with AUC 1.00 / 1.00 / 0.97 / 0.94 (BTC vs its EMA20 0.87; 7-day BTC and the coin's ATR only 0.75 / 0.76 — not purely calendar, not supported elsewhere); inside the batch it is 2 wins vs 5 losses, unreadable. Master 9 · 100 % is the FB_CONFIRM re-price (7 of 9 win at their own fills). With a WIN label on every side (net is two-point, its ranks inside the winners are funding): of the 7 real-strong variables 0 agree with backtest AND refused, 9 of all 49 do (luck p 0.65 by the review's run); on the backtest BTC leans the other way (−0.05 … −0.10, inside noise) and the refused rebuild is ≈ 0; the 60-day slide leans the other way on the backtest (−0.11 / −0.12, < 2 SE) but the real way in the refused. Best real splits (81 %): 7 of 8 are worse on the backtest, none ≥ 1 pt better; splits with real ≥ 75 % ∧ backtest ≥ 1 pt better ∧ refused same sign: 0 of 837. Blind spots: BTC intraday / ADX, breadth, open interest, run %, turnover (coverage < 85 %); only this one cell got a 3D. **Verdict: no filter in this cell.** What would change it: ≥ 10 new below ∧ noisy fills while BTC > −20 % off its 30-day high (read by hand at the batch reviews).
