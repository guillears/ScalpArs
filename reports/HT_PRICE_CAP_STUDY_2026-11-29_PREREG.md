# WILLY_HT price cap: 1.0 → 0.95 %? — theory and tests, written BEFORE any outcome was read (2026-11-29)
**Prior:** DL 85 / 87 (Bull-run 0.3 %), DL 660 (direction split: HT dearer aborts 5 · 60 % · +2.00, unscreened), DL 666 (25 real fills: 0.95 kills TAG only). New: the price move in the seconds between decision and order on every 2025–26 HT setup (Binance aggTrades), so a dose-response can be read.
**Already seen (not blind):** the DL 660 / 666 real-fill results, the price-unaware backtest outcomes of the same setups.
## Theory
- **T1 Chasing / overshoot (operator's reading: "it ran too much").** HT buys the first red 5m candle after a spike. If price jumps ~1 % in the ~7 s between decision and order, the dip is already bought back; fast buying overshoots and reverts, and the fixed −4 stop now sits 1 % closer to the dip's low. Predicts: the bigger the move, the lower the result AFTER entry; worked share and reach fall; the >1.0 group is the worst, 0.95–1.0 looks like it ("same bag").
- **T2 Continuation.** A fast bounce is demand returning — what HT bets on. Predicts: result after entry rises with the move.
- **T3 Sunk cost (null).** TP and stop are set from the fill, so a move already made does not change the odds (a martingale). Predicts: flat.
- **T4 Thin book.** The move is spread / one sweep on a thin coin. Predicts: the move reverts inside 30–60 s.
A 0.05-point change of the cap only matters if T1 holds AND steepens near 1 %. No theory makes 0.95 special: a threshold is credible only with a smooth dose-response around it.
## Data and method
Setups: reports/HT_BLOCKERS_AUDIT_2026-11-27.csv (1,142; te = signal bar close). Decision price D = last trade at te + 3.0 s (the DL 660 calibration), order price O = last trade at te + 9.7 s (live median lag ≈ 9.7 s), sensitivity O at 8 / 12 s and D at 1 / 6 s. move = O / D − 1. Entry = O × 1.001; exit +6 net / −4 / 24 h on 1m from the next minute (first minute after the entry second from ticks is not used: stated), funding in. Calibration: the same rebuild on the 65 real fills vs entry_book_drift_pct.
Cohorts: today's three filters (main) and all setups (context). Real fills (25) and real refusals stand beside, master leads.
## Tests (no other cell will be quoted as evidence)
1. Dose: bands ≤ 0 · 0–0.3 · 0.3–0.5 · 0.5–0.7 · 0.7–0.95 · 0.95–1.0 · 1.0–1.5 · > 1.5; rank correlation of move with net, day-clustered.
2. Cap grid none / 2 / 1.5 / 1.0 / 0.95 / 0.9 / 0.8 / 0.7 / 0.5 / 0.3: kept N · WR · avg · Σ · DCR · max DD, by half-year; killed group with P(mean < 0) by day bootstrap.
3. "Same bag": 0.8–1.0 vs 1.0–1.5 vs < 0.8 (path: worked share, reach, 60 s reversion).
4. Luck: month-stratified shuffle of the best cap against the family.
**Change to 0.95 only if:** the killed 0.95–1.0 group is below breakeven AND the neighbouring bands (0.7–0.95, 1.0–1.5) point the same way AND the master does not lose. Locked bar for an armed filter stays (N ≥ 15, ≥ 8 windows, P ≥ 0.95); below it = observe or operator's declared choice.
