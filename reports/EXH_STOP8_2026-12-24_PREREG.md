# EXH stop at 8 % — frozen 2026-12-24 before this run

Origin: reports/EXH_TOP_2026-12-24_PREREG.md addendum 1, where 8 % was a comparison cell. **Already seen (so not blind):** without funding, backtest +1.35 vs +1.08 %/day, max DD −44 vs −40, 5 of 6 half-years; B28 +1.33 vs +1.38, DD −23 vs −20. New here: real funding, extra stop cost, neighbours, month and coin concentration. EXH stops above 6 % were never tested before (DL 582 grid: 4 to 6 %).
**Theory.** EXH is wrong when buyers return, not on a normal bounce; 1.5 × ATR (max 6 %) is inside the bounce of a coin that has just spiked.
**Rule under test:** stop = 8 % of price for every EXH trade; TP 6 %, 24 h, 0.5 × 5× unchanged. Neighbours 7 / 9 % and own stop × 1.5.
**Costs:** real funding settled during the hold (Binance history), 0.19 % on stops and time exits, 0.065 % on targets; stress +0.10 and +0.30 % on every stop.
**Pass = all of:** ① backtest %/day up after funding, day-clustered P ≥ 0.95 · ② better in ≥ 5 of 6 half-years · ③ still better at the constant size that gives today's max DD · ④ 7 % and 9 % point the same way · ⑤ still better without its best month and without its best coin · ⑥ still better with +0.30 % on stops · ⑦ B28 not worse in %/day or max DD. Real trades lead: a fail on ⑦ = no change now, whatever the backtest says.
