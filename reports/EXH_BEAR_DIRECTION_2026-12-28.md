# EXH_BEAR80 results + direction of the bearish share — 2026-12-28 — BEAR80 and direction alone: NO CHANGE · part 2 built (DECISION_LOG 868)
Pre-registration: EXH_BEAR_DIRECTION_2026-12-28_PREREG.md (2 addenda). Exit of today (TP 6, stop min(1.5 × ATR, 6 %), 24 h); re-pricing parity on 200 kept trades: median gap 0.005 pts. Bearish share rebuilt vs recorded: mean gap 0.1 pt (backtest); B28 rebuilt vs live stamp: median gap 4.6 pts (coarser).
## BEAR80: signals ONLY this filter blocks
| period | blocked | kept |
|---|---|---|
| 2020-07 → 2023-01 | 135 · 46 % · +0.30 | 365 · 44 % · +0.13 |
| 2023-02 → 2025-01 | 161 · 43 % · +0.05 | 610 · 52 % · +0.98 |
| 2025-02 → 2026-11 | 132 · 48 % · −0.05 | 1,008 · 58 % · +1.21 |
| B28 | 11 · 55 % · +0.73 | 48 · 60 % · +1.16 |
| live | 0 (TOWNS 12-23 also blocked by OLD_TOP; −6.20) | 7 · 57 % · +1.10 |
- By level, all periods: 80-85 % +0.66 (98) · 85-90 % +0.41 (147) · > 90 % −0.46 (183, P<0 0.88; negative in all three periods, below the bar).
- Whole account OFF → ON: 2025-26 +2.66 → +2.70 %/day, DD −54 → −57, worst day −25 → −23; 2023-25 +1.01 → +1.01. B28 (EXH alone) +1.10 → +0.99, worst day −14 → −8.
## Direction
- Kept trades, 60 min: falling 858 · 54 % · +0.93; rising 798 · 54 % · +0.94. Same at 30 / 120 / 240 min.
- Coming off an extreme (> 80 % in the last 2 h, ≤ 80 now): 643 · 54 % · +0.95 vs the rest +0.95; 2025-26 +1.53 vs +1.11. 22 cells, best split luck 0.60.
- HOLO's shape (> 90 in 2 h, now 60-80): 70 · 49 % · +0.52; 2020-23 −1.80 (16), 2023-25 +0.45 (33), 2025-26 +2.41 (21): changes sign.
- > 80 and rising (60 min) 341 · 44 % · −0.02; > 80 and falling 20 · 55 % · +1.31 (12 of 20 in 2020-23; −1.41 / −2.35 on 4 + 4 later).
- Blocking entries that come off > 80: 2025-26 account +2.70 → +2.44; 2023-25 +1.01 → +0.88. Replacing BEAR80 by "> 80 and rising": +2.69 … +2.71.
## "Would it have entered before without BEAR80?"
- HOLO: no BEAR80 block. Its only earlier EXH signal (12-27 14:15 UTC) was blocked by volume ($8.0M < $20M).
- 59 of 428 BEAR80 blocks were followed by an entry in the same coin ≤ 12 h later (median 2 h): the earlier entry 2 % · −4.19, the later one 60 % · +1.68. Partly by construction: a coin that had already fallen 6 % rarely signals again.

# Part 2: direction + BTC strength ("reversal") — built as EXH_REVERSAL, DECISION_LOG 868
- Data fix: the old BTC file had no bars 2023-06 → 2024-05 (filled flat); merged file 2020-06 → 2026-12, 0 gaps; earlier runs void.
- Rule (round cuts, frozen after the scan, before the checks): bearish share down ≥ 5 points in 60 min ∧ BTC ≥ +0.25 % over the last 4 closed 1h bars ∧ BTC 1h ATR(14) ≥ 0.75 % → no EXH short.
- Backtest: 132 · 34 % · −1.09 vs the rest +1.09; −0.98 / −1.07 / −1.32 by period; P 0.99; 111 days, 104 coins, worst coin 9 % of the loss; 44 winners (> +4) and 87 losers blocked. Scan luck (day shuffle inside each period, 500 runs): 2D FALL60 < 0.01, OFF80 0.02.
- Each part is needed: share not falling +0.76 (222) · BTC down instead +1.37 (139) · ATR < 0.75 +1.18 (150). Dose: BTC 4 h ≥ 0.5 / 1 / 1.5 → −1.41 / −1.74 / −2.34; share fall ≥ 30 → −1.87. Weaker at ATR ≥ 0.5 (−0.18) and BTC ≥ 0 (−0.48).
- ADX alone: +DI ∧ ADX ≥ 25 on 15m +0.45, on 5m +1.26, on 1h +0.75 (coming off > 80): positive, no filter.
- On top of EXH_RALLY (865; 11 shared): 2025-26 skipped 24 · −0.93, EXH +1.10 → +1.13 %/day, account +2.74 → +2.76; 2023-25 skipped 37 · −0.64, account +1.06 → +1.10; DD unchanged.
- B28: 8 · 38 % · −1.45 vs 40 · 65 % · +1.69; EXH alone +0.99 → +1.22 %/day, DD −17 → −11 (rebuilt breadth; 3 of 8 are 1-3 points from the cut). Live: 0 of 7; HOLO had BTC −1.4 % over 4 h.
- Against: signals other filters refused 62 · +0.17 vs +0.15 (no split); DIST 42 · +1.15 vs +1.22 (no split).
- Engine BTC readings + rule vs study: 132 of 132 blocks, 0 differences on 1,973 signals (study's bearish share as input). With the bot's exact input (the same coins at both times, instead of the top 50 as it stood 60 min earlier): 130 · 35 % · −0.97 vs +1.08; −0.98 / −0.77 / −1.32 by period; 129 signals in common.
- Live [BREADTH] log differences over 60 min vs the rebuild: 92 % agreement on "easing".
- Scripts: scripts/EXH_BEAR_DIRECTION_2026-12-28_{1..9}.py (study record; they read the session's scratch data through SCRATCH).
