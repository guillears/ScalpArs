# DIST's bad stretch 2025-09-20 -> 10-08: what separated winners and losers (plan, 2026-12-28)
Operator: "analise in detail what happened here ... to try to identify winners vs loosers". Already seen before writing: the 44 trades, their per-day results, and which variables are unusual in the window (BTC 7-day change, BTC 4h ADX, premium, breadth, time since the spike).
- Theory A: BTC rallies hard for a week (alts follow), pumps keep getting bought, so a red candle after a pump is a pause. Prediction: DIST trades with BTC 7 d >= +5 % lose also OUTSIDE the window. Round cuts 3 / 5 / 8 / 10 shown.
- Theory B: the coins had no crowded shorts (premium ~ 0) = less fuel ... or the push was already old (hours since the spike). Tested the same way.
- Search: every variable, best cut inside the window (each side >= 10 trades), then the SAME cut on the 1,257 trades outside, with a shuffled null for the best window split and for how many transfer. All pairs of the 25 best.
- Independent: DIST signals refused by the RSI rule, B28, live.
- Pass: skipped mean < 0 outside the window with P >= 0.95 (day blocks), >= 3 of 4 periods, better %/day and max DD of the WHOLE account, neighbours agree. Else no change.
