# EXH_ENTRY_TIMING PREREG (2026-11-30, frozen before any result; research only)
Question (operator, BEAMX): could EXHAUSTION_SHORT enter earlier / at a higher price?
Prior: 5m RSI cross (FRENZY_TA_CATALOG 11-17) -0.21, 0/8; PEAK_SHORT_V2 / CONFIRMED_TOP 11-17/18 no cell; DIST forming candle (DIST_ENTRY_TIMING 11-20) worse;
FLATBASE limits above (11-26) worse. NEW here: EXH forming-bar cross, EXH limit above the signal price.
Seen before freezing: the BEAMX path only (1 live trade; not used to set a value).
Cohort: FRENZY-universe backtest rows (TP_GRID F7 = today's exit: TP min(20xATR,7) maker, SL min(1.5xATR,6), 24 h), >= 0.5 h after spike, one position per coin
applied per variant. BEAR80 not applied (paired comparison). Real: every EXH fill of the batch, 1m path, today's exit.
LATER (cohort fixed, limit sell maker at signal entry x (1+x), exits from its own fill, fill needs 1 tick through, stop may hit on the fill bar, TP may not;
cancelled if price first reaches -TP level or window ends = no trade): L1 x1/60m, L2 x2/60m, L3 x3/60m, L2_4h, L3_4h, L2_S0 (L2 with the stop left at the
original price), HALF2 (half at market, half at +2/60m; unfilled half = not traded).
EARLY (needs its own signal set incl. those the close would not confirm): E5 / E10 = forming 15m RSI14 <= 70 at the 5 / 10 min 5m close, previous 15m RSI > 70,
vd at that 5m close, spot share / OI from the last closed 15m row; EANY = first of 5 / 10 / close.
Cost: entry slip max(model, .10) taker .05; stop exits same; maker .02; real funding.
Pass (vs LIVE on the same cohort): delta sum/day-block CI lower > 0 on HOLDOUT (>= 2025-07-01) AND DESIGN, >= 5 of 7 halves, DCR >= LIVE, real-fill sum not worse. 10 cells -> quoted with that count.
