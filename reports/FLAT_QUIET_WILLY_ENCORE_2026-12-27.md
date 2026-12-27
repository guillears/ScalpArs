# HT's flat-quiet filter on WILLY and ENCORE (2026-12-27) - NO CHANGE
PREREG: FLAT_QUIET_WILLY_ENCORE_2026-12-27_PREREG.md. Format: trades, wins, avg per trade, %/day (size X 0.914). WILLY = 514 backtest rows on today's rules (24 master, 6 B28, 2 live real); ENCORE = 150 of 151 backtest re-buys on the DL 848 exit (5 B28, 1 live real). All four pre-registered reads FAIL on both.
- WILLY, frozen rule (BTC 1h ADX <= 20 and range <= 40): backtest 514, 61 %, -0.01, -0.05 %/day -> 373, 61 %, +0.03, -0.02; skipped 141, 63 %, -0.09, P(>= 0) 0.37. Master 24 -> 18, +1.26 -> +1.48 (skipped 6, 83 %, +0.61). B28 6 -> 5, +0.80 -> +0.31 %/day (skips a +20.7). Live 2 -> 1.
- WILLY range <= 40 alone: skipped 436, 62 %, -0.21, P 0.082 (bar 0.05), lower in 4 of 4 half-years; kept 78, 60 %, +1.12, -0.05 -> +0.10 %/day, DD -75 -> -19. Skips 85 % of the trades and contradicts the real fills: skipped master 17, 94 %, +1.32, B28 5, 100 %, +4.94.
- WILLY all pairs (51 variables, 106,601 cells, 300 day-block shuffles): best luck p 0.62, nothing.
- ENCORE, frozen rule: backtest 150, 39 %, +11.27, +0.57 %/day -> 127, 39 %, +12.36, +0.53; skipped 23, 39 %, +5.27. B28 5 -> 4, +1.17 -> +0.08 %/day (skips the +50.5). Live 1 -> 1.
- ENCORE range <= 40 alone: skipped 87, 39 %, +5.60 vs +19.11 kept (difference P 0.017), +0.57 -> +0.39 %/day: weaker, still well positive. Input for the ENCORE size review only.
- ADX <= 20 AND range <= the sleeve's median: WILLY (21 %) skipped 88, 60 %, -0.23, P(>= 0) 0.25, -0.05 -> -0.02 %/day; ENCORE (35 %) skipped 22, 41 %, +5.66, +0.57 -> +0.52.
- ADX <= 20 alone: WILLY skipped 157, 64 %, +0.01, -0.05 -> -0.04; ENCORE skipped 42, 38 %, +5.71, +0.57 -> +0.48.
- Limits: ETH not among the variables; backtest entries without order-book effects; real WILLY has 2 losses in 32.
