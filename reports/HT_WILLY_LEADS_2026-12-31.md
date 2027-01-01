# HT and WILLY leads, theory first (2026-12-31, research only, NO CHANGE)
Pre-registration: HT_WILLY_LEADS_2026-12-31_PREREG.md. Cells: trades, wins, average, %/day.
**HT (< $130M 24 h volume AND 5m EMA50 up < 1.5 % in an hour):** master 46, 70 %, +2.97, +2.65 -> 41, 73 %, +3.33, +2.65. Backtest +0.12 -> +0.32 %/day, DD -64 -> -32.
- H1: volume leg holds on refused signals (427, 32 %, -0.87 vs 305, 42 %, +0.13, p 0.002); the slow-average leg does not (not monotone, refused flat). H2: zone reaches +3 % in 45 % vs 62 %. H3: holds inside every half tested.
- Volume < $130M alone (post-hoc): backtest skips 129, 40 %, -0.14: +0.12 -> +0.20 %/day, DD -64 -> -34; account +2.75 -> +2.78. Master skips 22, 59 %, +1.95: +2.65 -> +1.83; B28 account +6.78 -> +5.17, B29 +3.58 -> +3.79. Real trades disagree -> no filter.
**WILLY (BTC 5m ADX > 25 AND EMA13-50 gap < 5 %):** master 32, +2.04, +0.67 -> 26, +2.74, +0.74. Backtest -0.03 -> +0.10 %/day.
- W1 ADX 40+ 50, 42 %, -1.47, flat below 30-40 otherwise. W2 FAIL: BTC up is worse (-0.88) than down (-0.40). W3 FAIL: 11 definitions of "stretched", split at the median inside strong BTC: kept low / high about equal.
- W4 FAIL: HT goes the other way; ENCORE only weaker, still +5.36. W5 refused: -0.76 vs -0.48, p 0.03, both losing. -> DROPPED.
