# Ask vacuum (LONG): historical backtest, 2026-11-30 — research only, no bot change
**Verdict: 🔴 FAIL on every universe group. Not built.** Plan, frozen cuts and pass marks written before any historical outcome: ASK_VACUUM_BT_2026-11-30_PREREG.md.

**Question.** Does a long opened when sell orders empty out while buyers eat them pay, on which universe, and can winners be told from losers (BTC included)?
**Method.** Binance bookDepth archive (~30 s snapshots) + 1m klines, 47 blocks of 2 trade days (94 days, 2026-01 → 2026-11-14), 909 USDT perps incl. delisted. Entry open of m+2 · TP 5 maker · stop 3 · 24 h · taker .05 / maker .02 · slip .10 · real funding · one position per coin. About 13 % of listed coin-days have no archive book (404 at Binance) and are absent.
**Limits.** No funding is charged on November entries (the monthly file is not published: 426 of 6,123 main-layer rows; 22 of 831 in the confirmation), coins that delist inside the hold drop out (walk drops paths with > 3 % missing bars), and the 4 h-window CI treats neighbouring windows as independent (favours the sleeve). The archive does not reproduce the recorder's triggers (PREREG parity: 5 % / 19 % overlap); this tests the THEORY on the true depth, not the recorder's exact sleeve. The same-day random control mixes minutes before and after a fall: the BTC section therefore also uses random minutes from the same BTC bucket (added after the first BTC read, declared). The luck test rotates outcomes by whole days (about 45 rotations per half, so the smallest p is about 0.02).

## Main table

## ±0.2 % · V 0.35 — openers 188,291, coins 813, days 94
| layer · group | n | /day | WR / BE | avg % (95 % CI) | random entry | Δ (CI) | Kelly floor | months + | slip .20 | 4 h variant |
|---|---|---|---|---|---|---|---|---|---|---|
| V · ALL | 58,805 | 626 | 40% / 43% | -0.24 (-0.35 … -0.11) | -0.34 | +0.10 (-0.01 … +0.22) | -0.07 | 1/11 | -0.41 | -0.22 |
| + EATEN · ALL | 27,423 | 292 | 40% / 42% | -0.17 (-0.30 … -0.03) | -0.13 | -0.03 (-0.18 … +0.14) | -0.05 | 2/11 | -0.33 | -0.18 |
| + ASK · ALL | 16,728 | 178 | 39% / 44% | -0.32 (-0.46 … -0.16) | -0.34 | +0.03 (-0.11 … +0.16) | -0.10 | 1/11 | -0.49 | -0.26 |
| all · ALL | 6,123 | 65 | 39% / 42% | -0.22 (-0.43 … +0.01) | -0.14 | -0.07 (-0.28 … +0.14) | -0.07 | 2/11 | -0.38 | -0.17 |
| all · FRENZY | 1,328 | 14 | 39% / 40% | -0.11 (-0.32 … +0.10) | +0.06 | -0.16 (-0.43 … +0.09) | -0.06 | 3/11 | -0.27 | +0.01 |
| all · NON-FRENZY | 4,797 | 51 | 39% / 42% | -0.24 (-0.51 … +0.00) | -0.20 | -0.04 (-0.31 … +0.20) | -0.08 | 2/11 | -0.41 | -0.23 |
| all · TOP 50 volume | 1,918 | 20 | 38% / 41% | -0.27 (-0.48 … -0.05) | -0.17 | -0.10 (-0.35 … +0.15) | -0.09 | 2/11 | -0.43 | -0.17 |
| all · rest | 4,219 | 45 | 39% / 42% | -0.19 (-0.46 … +0.07) | -0.13 | -0.05 (-0.30 … +0.19) | -0.07 | 1/11 | -0.36 | -0.18 |
| all · LIVE-LIKE HOT | 2,827 | 30 | 38% / 41% | -0.21 (-0.39 … -0.03) | -0.03 | -0.17 (-0.39 … +0.05) | -0.07 | 3/11 | -0.37 | -0.13 |

## ±1 % · V 0.35 — openers 36,030, coins 810, days 94
| layer · group | n | /day | WR / BE | avg % (95 % CI) | random entry | Δ (CI) | Kelly floor | months + | slip .20 | 4 h variant |
|---|---|---|---|---|---|---|---|---|---|---|
| V · ALL | 13,281 | 141 | 40% / 43% | -0.21 (-0.37 … -0.03) | -0.37 | +0.16 (-0.06 … +0.45) | -0.07 | 2/11 | -0.38 | -0.17 |
| + EATEN · ALL | 2,267 | 24 | 41% / 41% | -0.03 (-0.36 … +0.29) | +0.10 | -0.14 (-0.64 … +0.39) | -0.03 | 4/11 | -0.19 | -0.06 |
| + ASK · ALL | 5,627 | 60 | 38% / 44% | -0.35 (-0.52 … -0.17) | -0.48 | +0.13 (-0.03 … +0.30) | -0.13 | 2/11 | -0.53 | -0.28 |
| all · ALL | 445 | 5 | 39% / 41% | -0.14 (-0.64 … +0.36) | +0.15 | -0.29 (-0.84 … +0.27) | -0.09 | 4/11 | -0.31 | -0.10 |
| all, ask ≥ $6k · ALL | 1,393 | 15 | 40% / 41% | -0.08 (-0.43 … +0.25) | +0.24 | -0.33 (-0.76 … +0.11) | -0.05 | 4/11 | -0.24 | -0.19 |
| all · FRENZY | 202 | 2 | 36% / 40% | -0.35 (-1.03 … +0.32) | +0.14 | -0.48 (-1.31 … +0.31) | -0.16 | 3/11 | -0.51 | -0.14 |
| all · NON-FRENZY | 243 | 3 | 42% / 41% | +0.03 (-0.55 … +0.60) | +0.16 | -0.13 (-0.76 … +0.43) | -0.08 | 6/11 | -0.13 | -0.08 |
| all · TOP 50 volume | 267 | 3 | 40% / 41% | -0.09 (-0.74 … +0.57) | -0.17 | +0.09 (-0.59 … +0.79) | -0.10 | 4/11 | -0.25 | +0.10 |
| all · rest | 178 | 2 | 38% / 41% | -0.23 (-0.84 … +0.33) | +0.63 | -0.86 (-1.65 … -0.18) | -0.15 | 3/11 | -0.39 | -0.41 |
| all · LIVE-LIKE HOT | 335 | 4 | 39% / 41% | -0.14 (-0.78 … +0.46) | +0.03 | -0.18 (-0.88 … +0.49) | -0.10 | 4/11 | -0.31 | -0.05 |

## ±0.2 % · V 0.50 — openers 420,597, coins 813, days 94
| layer · group | n | /day | WR / BE | avg % (95 % CI) | random entry | Δ (CI) | Kelly floor | months + | slip .20 | 4 h variant |
|---|---|---|---|---|---|---|---|---|---|---|
| V · ALL | 99,584 | 1059 | 40% / 43% | -0.25 (-0.37 … -0.13) | -0.36 | +0.12 (+0.01 … +0.22) | -0.07 | 1/11 | -0.43 | -0.24 |
| + EATEN · ALL | 54,731 | 582 | 39% / 42% | -0.20 (-0.30 … -0.09) | -0.17 | -0.02 (-0.12 … +0.08) | -0.05 | 1/11 | -0.37 | -0.20 |
| + ASK · ALL | 49,345 | 525 | 39% / 44% | -0.31 (-0.44 … -0.18) | -0.38 | +0.07 (-0.04 … +0.18) | -0.09 | 1/11 | -0.48 | -0.27 |
| all · ALL | 22,292 | 237 | 39% / 42% | -0.23 (-0.36 … -0.10) | -0.16 | -0.07 (-0.20 … +0.07) | -0.06 | 1/11 | -0.40 | -0.20 |
| all · FRENZY | 4,945 | 53 | 39% / 40% | -0.12 (-0.25 … -0.00) | -0.10 | -0.02 (-0.17 … +0.13) | -0.04 | 3/11 | -0.29 | -0.07 |
| all · NON-FRENZY | 17,380 | 185 | 39% / 42% | -0.26 (-0.41 … -0.11) | -0.18 | -0.08 (-0.23 … +0.07) | -0.07 | 1/11 | -0.43 | -0.24 |
| all · TOP 50 volume | 6,287 | 67 | 37% / 41% | -0.31 (-0.42 … -0.18) | -0.35 | +0.04 (-0.09 … +0.18) | -0.08 | 2/11 | -0.47 | -0.21 |
| all · rest | 16,106 | 171 | 39% / 42% | -0.21 (-0.36 … -0.05) | -0.09 | -0.11 (-0.27 … +0.05) | -0.06 | 3/11 | -0.37 | -0.20 |
| all · LIVE-LIKE HOT | 10,276 | 109 | 38% / 41% | -0.26 (-0.35 … -0.15) | -0.13 | -0.13 (-0.24 … -0.01) | -0.07 | 1/11 | -0.42 | -0.19 |

## ±1 % · V 0.50 — openers 94,890, coins 814, days 94
| layer · group | n | /day | WR / BE | avg % (95 % CI) | random entry | Δ (CI) | Kelly floor | months + | slip .20 | 4 h variant |
|---|---|---|---|---|---|---|---|---|---|---|
| V · ALL | 35,548 | 378 | 39% / 43% | -0.23 (-0.35 … -0.11) | -0.28 | +0.05 (-0.07 … +0.20) | -0.07 | 1/11 | -0.40 | -0.21 |
| + EATEN · ALL | 7,889 | 84 | 39% / 41% | -0.18 (-0.31 … -0.06) | +0.05 | -0.24 (-0.43 … -0.02) | -0.06 | 3/11 | -0.35 | -0.19 |
| + ASK · ALL | 15,683 | 167 | 38% / 44% | -0.33 (-0.46 … -0.19) | -0.40 | +0.08 (-0.05 … +0.20) | -0.11 | 1/11 | -0.51 | -0.27 |
| all · ALL | 2,536 | 27 | 38% / 41% | -0.24 (-0.41 … -0.08) | -0.09 | -0.16 (-0.36 … +0.05) | -0.08 | 2/11 | -0.41 | -0.23 |
| all, ask ≥ $6k · ALL | 6,349 | 68 | 39% / 41% | -0.16 (-0.29 … -0.04) | +0.09 | -0.25 (-0.41 … -0.08) | -0.05 | 3/11 | -0.33 | -0.19 |
| all · FRENZY | 1,043 | 11 | 37% / 40% | -0.21 (-0.44 … +0.04) | -0.04 | -0.17 (-0.47 … +0.13) | -0.08 | 3/11 | -0.38 | -0.09 |
| all · NON-FRENZY | 1,494 | 16 | 38% / 42% | -0.26 (-0.51 … -0.03) | -0.12 | -0.15 (-0.42 … +0.13) | -0.09 | 3/11 | -0.43 | -0.33 |
| all · TOP 50 volume | 1,541 | 16 | 36% / 41% | -0.34 (-0.54 … -0.14) | -0.35 | +0.01 (-0.24 … +0.26) | -0.11 | 1/11 | -0.50 | -0.28 |
| all · rest | 997 | 11 | 40% / 41% | -0.09 (-0.34 … +0.15) | +0.33 | -0.43 (-0.79 … -0.10) | -0.06 | 3/11 | -0.26 | -0.14 |
| all · LIVE-LIKE HOT | 1,911 | 20 | 37% / 41% | -0.32 (-0.52 … -0.13) | -0.22 | -0.10 (-0.33 … +0.14) | -0.10 | 1/11 | -0.48 | -0.27 |

reference: every control minute, per band {'02': -0.348, '02v5': -0.334, '1': -0.39, '1v5': -0.323}

per month ±0.2 % · V 0.35
       n    wr   avg  ctrl
mo                        
01   249  0.31 -0.91 -1.20
02   352  0.36 -0.39 -0.27
03   444  0.36 -0.41 -0.05
04   454  0.38 -0.22  0.37
05   571  0.40 -0.18 -0.12
06   682  0.38 -0.39 -0.49
07   421  0.32 -0.75 -0.16
08   691  0.42  0.05 -0.15
09   796  0.39 -0.19  0.29
10  1037  0.46  0.34  0.01
11   426  0.35 -0.52 -0.72
concentration coin/day {'coinc': np.float64(0.05), 'dayc': np.float64(0.32)} median ask $ 4161
path {'never worked (<+1 before −3), loser': '1600 (26%) avg -3.15', 'gave back (≥+1, loser)': '2145 (35%) avg -2.97', 'captured': '2378 (39%) avg +4.25'} {'SL': 0.55, 'TP': 0.32, 'TIME': 0.13}
  size 0.1, max 5 open: DCR -0.92 %/trade-day, max DD -59%
  size 0.5, max 5 open: DCR -5.40 %/trade-day, max DD -100%

per month ±1 % · V 0.35
     n    wr   avg  ctrl
mo                      
01  15  0.47  0.49 -0.78
02  26  0.27 -1.08  0.67
03  43  0.28 -1.14 -0.24
04  46  0.46  0.40  0.41
05  38  0.45  0.16 -0.31
06  51  0.37 -0.31 -0.36
07  26  0.31 -0.78 -0.28
08  69  0.45  0.41  0.24
09  61  0.41 -0.02  0.72
10  57  0.39 -0.12  0.58
11  13  0.38 -0.17 -0.36
concentration coin/day {'coinc': np.float64(0.43), 'dayc': np.float64(1.15)} median ask $ 36153
path {'never worked (<+1 before −3), loser': '136 (31%) avg -3.27', 'gave back (≥+1, loser)': '135 (30%) avg -3.14', 'captured': '174 (39%) avg +4.63'} {'SL': 0.59, 'TP': 0.37, 'TIME': 0.04}
  size 0.1, max 5 open: DCR -0.22 %/trade-day, max DD -21%
  size 0.5, max 5 open: DCR -1.19 %/trade-day, max DD -72%

Concentration (±0.2 %, layer all): 29 of 94 days positive; best day 2026-10-15 +419 % summed; without it −0.30 per trade.
The DCR lines above take the first 5 open trades (shared book) over the 94 sampled days.

## BTC direction
```

# BTC — ±0.2 % · V 0.35; day units (94 days). Δ = trade minus random entry of the same coin and day

btc1h: sign split up−down -0.23, day-rotation p 0.06
  (-99.0, -0.5]: n 1194 / 74 d · 46% · +0.31 · random -0.80 · Δ +1.12 · day-mean -0.16
  (-0.5, 0.0]: n 2211 / 94 d · 37% · -0.35 · random -0.10 · Δ -0.25 · day-mean -0.43
  (0.0, 0.5]: n 2104 / 94 d · 37% · -0.33 · random +0.11 · Δ -0.43 · day-mean -0.39
  (0.5, 99.0]: n 614 / 70 d · 37% · -0.38 · random +0.11 · Δ -0.49 · day-mean -0.62

btc4h: sign split up−down -0.26, day-rotation p 0.08
  (-99, -2]: n 463 / 22 d · 54% · +0.91 · random -0.81 · Δ +1.72 · day-mean +0.65
  (-2, -1]: n 774 / 56 d · 40% · -0.22 · random -0.95 · Δ +0.73 · day-mean -0.06
  (-1, 0]: n 2226 / 94 d · 38% · -0.27 · random -0.23 · Δ -0.04 · day-mean -0.45
  (0, 1]: n 2170 / 94 d · 37% · -0.35 · random +0.21 · Δ -0.56 · day-mean -0.40
  (1, 99]: n 490 / 56 d · 36% · -0.39 · random +0.59 · Δ -0.98 · day-mean -0.89

btc12h: sign split up−down -0.40, day-rotation p 0.03
  (-99, -2]: n 1004 / 33 d · 43% · +0.08 · random -0.94 · Δ +1.02 · day-mean +0.28
  (-2, 0]: n 2391 / 93 d · 41% · -0.08 · random -0.16 · Δ +0.08 · day-mean -0.19
  (0, 2]: n 2386 / 90 d · 36% · -0.42 · random +0.09 · Δ -0.50 · day-mean -0.48
  (2, 99]: n 342 / 29 d · 33% · -0.57 · random +0.71 · Δ -1.30 · day-mean -0.70

btc24h: sign split up−down -0.34, day-rotation p 0.13
  (-99, -4]: n 471 / 14 d · 48% · +0.48 · random -0.67 · Δ +1.16 · day-mean +0.48
  (-4, -2]: n 939 / 40 d · 45% · +0.20 · random -0.48 · Δ +0.69 · day-mean -0.20
  (-2, 0]: n 1951 / 84 d · 38% · -0.32 · random -0.22 · Δ -0.09 · day-mean -0.31
  (0, 2]: n 1973 / 86 d · 36% · -0.46 · random +0.11 · Δ -0.56 · day-mean -0.58
  (2, 99]: n 789 / 31 d · 38% · -0.25 · random +0.16 · Δ -0.40 · day-mean -1.03

btcday: sign split up−down -0.32, day-rotation p 0.10
  (-99, -2]: n 769 / 26 d · 38% · -0.32 · random -1.40 · Δ +1.08 · day-mean +1.07
  (-2, 0]: n 2856 / 90 d · 42% · -0.02 · random -0.19 · Δ +0.17 · day-mean -0.25
  (0, 2]: n 2121 / 86 d · 35% · -0.49 · random +0.17 · Δ -0.64 · day-mean -0.57
  (2, 99]: n 377 / 18 d · 42% · +0.06 · random +1.03 · Δ -0.98 · day-mean -0.92

btcema: sign split up−down -0.20, day-rotation p 0.33
  (-99, 0]: n 3361 / 50 d · 40% · -0.12 · random -0.29 · Δ +0.17 · day-mean -0.34
  (0, 99]: n 2762 / 44 d · 37% · -0.33 · random +0.04 · Δ -0.36 · day-mean -0.42

btctrend: sign split up−down +0.47, day-rotation p 0.02
  (-2, 0]: n 4134 / 74 d · 37% · -0.37 · random -0.23 · Δ -0.13 · day-mean -0.43
  (0, 2]: n 1989 / 20 d · 43% · +0.10 · random +0.03 · Δ +0.07 · day-mean -0.17

breadth: sign split up−down -0.41, day-rotation p 0.01
  (-1, 25]: n 1533 / 87 d · 42% · +0.01 · random -0.60 · Δ +0.62 · day-mean -0.08
  (25, 40]: n 1352 / 94 d · 41% · -0.01 · random -0.10 · Δ +0.09 · day-mean -0.49
  (40, 60]: n 1437 / 92 d · 37% · -0.39 · random +0.04 · Δ -0.42 · day-mean -0.45
  (60, 101]: n 1801 / 93 d · 36% · -0.42 · random +0.07 · Δ -0.48 · day-mean -0.53

open15: sign split up−down +0.23, day-rotation p 0.15
  (-1, 5]: n 37 / 25 d · 38% · -0.44 · random -0.48 · Δ +0.05 · day-mean -0.53
  (5, 15]: n 1045 / 90 d · 36% · -0.44 · random +0.29 · Δ -0.72 · day-mean -0.26
  (15, 40]: n 3039 / 94 d · 36% · -0.41 · random +0.03 · Δ -0.43 · day-mean -0.53
  (40, 99999]: n 2002 / 85 d · 44% · +0.20 · random -0.63 · Δ +0.82 · day-mean -0.21

# BTC — ±1 % · V 0.35; day units (91 days). Δ = trade minus random entry of the same coin and day

btc1h: sign split up−down -0.92, day-rotation p 0.00
  (-99.0, -0.5]: n 92 / 28 d · 52% · +0.91 · random -0.10 · Δ +1.02 · day-mean -0.13
  (-0.5, 0.0]: n 144 / 64 d · 40% · -0.11 · random +0.21 · Δ -0.32 · day-mean -0.23
  (0.0, 0.5]: n 161 / 71 d · 35% · -0.44 · random +0.46 · Δ -0.89 · day-mean -0.29
  (0.5, 99.0]: n 48 / 29 d · 27% · -1.28 · random -0.60 · Δ -0.68 · day-mean -0.80

btc4h: sign split up−down -0.68, day-rotation p 0.03
  (-99, -2]: n 17 / 6 d · 59% · +1.44 · random +0.33 · Δ +1.11 · day-mean +0.86
  (-2, -1]: n 44 / 21 d · 43% · +0.09 · random +0.08 · Δ +0.00 · day-mean -0.23
  (-1, 0]: n 201 / 69 d · 41% · +0.04 · random -0.20 · Δ +0.24 · day-mean -0.28
  (0, 1]: n 139 / 73 d · 35% · -0.46 · random +0.67 · Δ -1.13 · day-mean -0.61
  (1, 99]: n 44 / 22 d · 32% · -0.82 · random +0.09 · Δ -0.91 · day-mean -0.41

btc12h: sign split up−down -0.25, day-rotation p 0.54
  (-99, -2]: n 43 / 14 d · 37% · -0.36 · random -0.52 · Δ +0.17 · day-mean +0.06
  (-2, 0]: n 184 / 64 d · 41% · +0.06 · random +0.08 · Δ -0.02 · day-mean +0.47
  (0, 2]: n 192 / 64 d · 38% · -0.25 · random +0.21 · Δ -0.45 · day-mean -0.67
  (2, 99]: n 26 / 12 d · 35% · -0.44 · random +1.30 · Δ -1.74 · day-mean -0.88

btc24h: sign split up−down -0.30, day-rotation p 0.52
  (-99, -4]: n 23 / 7 d · 43% · +0.22 · random +0.02 · Δ +0.21 · day-mean +0.36
  (-4, -2]: n 63 / 23 d · 41% · -0.04 · random -0.33 · Δ +0.29 · day-mean +0.50
  (-2, 0]: n 159 / 59 d · 40% · -0.03 · random +0.52 · Δ -0.55 · day-mean +0.19
  (0, 2]: n 115 / 51 d · 30% · -0.90 · random -0.07 · Δ -0.83 · day-mean -0.98
  (2, 99]: n 85 / 19 d · 46% · +0.50 · random +0.14 · Δ +0.36 · day-mean -0.50

btcday: sign split up−down -0.70, day-rotation p 0.03
  (-99, -2]: n 36 / 14 d · 42% · -0.01 · random -1.22 · Δ +1.21 · day-mean +0.99
  (-2, 0]: n 251 / 64 d · 42% · +0.12 · random +0.11 · Δ +0.01 · day-mean -0.03
  (0, 2]: n 124 / 59 d · 33% · -0.64 · random +0.37 · Δ -1.01 · day-mean -0.65
  (2, 99]: n 34 / 14 d · 35% · -0.43 · random +1.07 · Δ -1.49 · day-mean -0.25

btcema: sign split up−down +0.50, day-rotation p 0.20
  (-99, 0]: n 213 / 48 d · 36% · -0.40 · random +0.13 · Δ -0.54 · day-mean -0.37
  (0, 99]: n 232 / 43 d · 42% · +0.10 · random +0.16 · Δ -0.06 · day-mean +0.30

btctrend: sign split up−down +0.14, day-rotation p 0.83
  (-2, 0]: n 322 / 71 d · 39% · -0.18 · random -0.00 · Δ -0.18 · day-mean -0.02
  (0, 2]: n 123 / 20 d · 40% · -0.04 · random +0.54 · Δ -0.58 · day-mean -0.20

breadth: sign split up−down +0.35, day-rotation p 0.30
  (-1, 25]: n 87 / 41 d · 34% · -0.55 · random +0.08 · Δ -0.64 · day-mean -0.38
  (25, 40]: n 101 / 50 d · 40% · -0.09 · random +0.53 · Δ -0.63 · day-mean -0.22
  (40, 60]: n 113 / 61 d · 41% · -0.01 · random +0.25 · Δ -0.26 · day-mean +0.03
  (60, 101]: n 144 / 58 d · 40% · -0.03 · random -0.16 · Δ +0.13 · day-mean -0.63

open15: sign split up−down +0.33, day-rotation p 0.34
  (-1, 5]: n 259 / 78 d · 37% · -0.28 · random +0.29 · Δ -0.57 · day-mean -0.12
  (5, 15]: n 80 / 45 d · 34% · -0.59 · random +0.71 · Δ -1.30 · day-mean -0.59
  (15, 40]: n 41 / 23 d · 20% · -1.78 · random -1.14 · Δ -0.64 · day-mean -1.56
  (40, 99999]: n 65 / 17 d · 65% · +2.00 · random -0.29 · Δ +2.29 · day-mean +0.70
```
Same BTC bucket, random minutes (post-hoc, declared):
```
02 btc1h (-99.0, -0.5] n 1194 / 74 d avg +0.31 day-CI (-0.33 … +0.79) | random minutes in the bucket -0.18 (n 52248, day-mean +0.03) | day-paired Δ -0.19 (-0.67 … +0.28) | halves ['-0.48 (n 459)', '+0.81 (n 735)'] | top day +222 of +374 | without top day +0.15 | months+ 5/11 | slip.20 +0.15
02 btc1h (-0.5, 0.0] n 2211 / 94 d avg -0.35 day-CI (-0.63 … -0.04) | random minutes in the bucket -0.34 (n 287480, day-mean -0.31) | day-paired Δ -0.11 (-0.38 … +0.16) | halves ['-0.06 (n 865)', '-0.53 (n 1346)'] | top day +230 of -767 | without top day -0.47 | months+ 3/11 | slip.20 -0.52
02 btc1h (0.0, 99.0] n 2718 / 94 d avg -0.34 day-CI (-0.63 … -0.01) | random minutes in the bucket -0.34 (n 332867, day-mean -0.35) | day-paired Δ -0.11 (-0.28 … +0.07) | halves ['-0.48 (n 1106)', '-0.25 (n 1612)'] | top day +209 of -926 | without top day -0.43 | months+ 2/11 | slip.20 -0.51
02 btc4h (-99, -2] n 463 / 22 d avg +0.91 day-CI (-0.16 … +1.62) | random minutes in the bucket +0.34 (n 11383, day-mean +0.48) | day-paired Δ -0.09 (-0.93 … +0.67) | halves ['+0.02 (n 230)', '+1.79 (n 233)'] | top day +299 of +422 | without top day +0.41 | months+ 5/9 | slip.20 +0.76
02 btc4h (-2, -1] n 774 / 56 d avg -0.22 day-CI (-0.87 … +0.47) | random minutes in the bucket -0.30 (n 42352, day-mean -0.04) | day-paired Δ +0.05 (-0.49 … +0.62) | halves ['-0.88 (n 311)', '+0.23 (n 463)'] | top day +205 of -168 | without top day -0.57 | months+ 3/11 | slip.20 -0.39
02 btc4h (-1, 0] n 2226 / 94 d avg -0.27 day-CI (-0.61 … +0.06) | random minutes in the bucket -0.29 (n 278219, day-mean -0.21) | day-paired Δ -0.24 (-0.48 … -0.00) | halves ['-0.20 (n 865)', '-0.32 (n 1361)'] | top day +218 of -609 | without top day -0.38 | months+ 3/11 | slip.20 -0.44
02 btc4h (0, 99] n 2660 / 94 d avg -0.36 day-CI (-0.65 … -0.04) | random minutes in the bucket -0.39 (n 340641, day-mean -0.45) | day-paired Δ -0.03 (-0.25 … +0.22) | halves ['-0.36 (n 1024)', '-0.36 (n 1636)'] | top day +212 of -962 | without top day -0.45 | months+ 1/11 | slip.20 -0.53
02 btc12h (-99, -2] n 1004 / 33 d avg +0.08 day-CI (-0.69 … +0.79) | random minutes in the bucket -0.40 (n 53665, day-mean +0.14) | day-paired Δ +0.24 (-0.40 … +0.89) | halves ['-0.38 (n 508)', '+0.54 (n 496)'] | top day +361 of +79 | without top day -0.36 | months+ 5/11 | slip.20 -0.09
02 btc12h (-2, 0] n 2391 / 93 d avg -0.08 day-CI (-0.53 … +0.36) | random minutes in the bucket -0.27 (n 278252, day-mean -0.07) | day-paired Δ -0.11 (-0.38 … +0.16) | halves ['-0.32 (n 943)', '+0.07 (n 1448)'] | top day +421 of -200 | without top day -0.29 | months+ 5/11 | slip.20 -0.25
02 btc12h (0, 99] n 2728 / 90 d avg -0.44 day-CI (-0.71 … -0.14) | random minutes in the bucket -0.36 (n 340678, day-mean -0.50) | day-paired Δ -0.10 (-0.34 … +0.15) | halves ['-0.32 (n 979)', '-0.51 (n 1749)'] | top day +201 of -1197 | without top day -0.53 | months+ 1/11 | slip.20 -0.61
02 btc24h (-99, -4] n 471 / 14 d avg +0.48 day-CI (-0.52 … +1.30) | random minutes in the bucket -0.07 (n 21911, day-mean +0.22) | day-paired Δ +0.27 (-0.39 … +0.85) | halves ['+0.01 (n 268)', '+1.11 (n 203)'] | top day +237 of +227 | without top day -0.03 | months+ 4/7 | slip.20 +0.32
02 btc24h (-4, -2] n 939 / 40 d avg +0.20 day-CI (-0.59 … +0.84) | random minutes in the bucket -0.16 (n 86638, day-mean +0.14) | day-paired Δ -0.15 (-0.81 … +0.51) | halves ['-0.10 (n 415)', '+0.44 (n 524)'] | top day +231 of +190 | without top day -0.05 | months+ 5/11 | slip.20 +0.04
02 btc24h (-2, 0] n 1951 / 84 d avg -0.32 day-CI (-0.66 … +0.05) | random minutes in the bucket -0.25 (n 229878, day-mean -0.23) | day-paired Δ -0.09 (-0.40 … +0.23) | halves ['-0.60 (n 752)', '-0.15 (n 1199)'] | top day +196 of -625 | without top day -0.43 | months+ 2/11 | slip.20 -0.49
02 btc24h (0, 99] n 2762 / 87 d avg -0.40 day-CI (-0.69 … -0.10) | random minutes in the bucket -0.45 (n 334168, day-mean -0.58) | day-paired Δ -0.03 (-0.25 … +0.21) | halves ['-0.32 (n 995)', '-0.45 (n 1767)'] | top day +206 of -1111 | without top day -0.49 | months+ 2/11 | slip.20 -0.57
02 breadth (-1, 25] n 1533 / 87 d avg +0.01 day-CI (-0.55 … +0.58) | random minutes in the bucket -0.34 (n 125601, day-mean -0.07) | day-paired Δ -0.04 (-0.39 … +0.31) | halves ['-0.29 (n 724)', '+0.28 (n 809)'] | top day +376 of +19 | without top day -0.26 | months+ 4/11 | slip.20 -0.15
02 breadth (25, 40] n 1352 / 94 d avg -0.01 day-CI (-0.61 … +0.50) | random minutes in the bucket -0.29 (n 154479, day-mean -0.26) | day-paired Δ -0.23 (-0.55 … +0.08) | halves ['-0.27 (n 517)', '+0.14 (n 835)'] | top day +270 of -19 | without top day -0.24 | months+ 4/11 | slip.20 -0.18
02 breadth (40, 101] n 3238 / 94 d avg -0.41 day-CI (-0.65 … -0.14) | random minutes in the bucket -0.34 (n 392515, day-mean -0.38) | day-paired Δ -0.12 (-0.31 … +0.09) | halves ['-0.38 (n 1189)', '-0.42 (n 2049)'] | top day +198 of -1318 | without top day -0.48 | months+ 0/11 | slip.20 -0.58
1 btc1h (-99.0, -0.5] n 92 / 28 d avg +0.91 day-CI (-0.79 … +2.00) | random minutes in the bucket -0.24 (n 11112, day-mean +0.01) | day-paired Δ -0.17 (-1.47 … +1.11) | halves ['-1.19 (n 27)', '+1.79 (n 65)'] | top day +86 of +84 | without top day -0.02 | months+ 6/11 | slip.20 +0.76
1 btc1h (-0.5, 0.0] n 144 / 64 d avg -0.11 day-CI (-0.62 … +0.44) | random minutes in the bucket -0.37 (n 58170, day-mean -0.30) | day-paired Δ -0.02 (-0.68 … +0.67) | halves ['-0.08 (n 76)', '-0.14 (n 68)'] | top day +16 of -16 | without top day -0.23 | months+ 4/11 | slip.20 -0.27
1 btc1h (0.0, 99.0] n 209 / 78 d avg -0.63 day-CI (-1.15 … -0.08) | random minutes in the bucket -0.43 (n 68354, day-mean -0.34) | day-paired Δ -0.10 (-0.77 … +0.58) | halves ['-0.28 (n 95)', '-0.92 (n 114)'] | top day +19 of -132 | without top day -0.74 | months+ 3/11 | slip.20 -0.80
1 btc4h (-99, -2] n 17 / 6 d avg +1.44 day-CI (-1.48 … +3.29) | random minutes in the bucket -0.06 (n 2472, day-mean +0.07) | day-paired Δ +1.10 (-1.74 … +3.82) | halves ['-0.66 (n 9)', '+3.81 (n 8)'] | top day +26 of +25 | without top day -0.11 | months+ 4/6 | slip.20 +1.30
1 btc4h (-2, -1] n 44 / 21 d avg +0.09 day-CI (-1.28 … +1.35) | random minutes in the bucket -0.50 (n 10592, day-mean -0.17) | day-paired Δ +0.08 (-1.42 … +1.65) | halves ['-0.77 (n 15)', '+0.53 (n 29)'] | top day +10 of +4 | without top day -0.14 | months+ 4/10 | slip.20 -0.07
1 btc4h (-1, 0] n 201 / 69 d avg +0.04 day-CI (-0.84 … +0.89) | random minutes in the bucket -0.39 (n 55161, day-mean -0.24) | day-paired Δ -0.09 (-0.76 … +0.59) | halves ['+0.04 (n 87)', '+0.04 (n 114)'] | top day +86 of +8 | without top day -0.45 | months+ 5/11 | slip.20 -0.12
1 btc4h (0, 99] n 183 / 80 d avg -0.54 day-CI (-1.09 … +0.02) | random minutes in the bucket -0.38 (n 69411, day-mean -0.40) | day-paired Δ -0.08 (-0.71 … +0.64) | halves ['-0.58 (n 87)', '-0.51 (n 96)'] | top day +19 of -99 | without top day -0.66 | months+ 2/11 | slip.20 -0.71
1 btc12h (-99, -2] n 43 / 14 d avg -0.36 day-CI (-1.79 … +1.21) | random minutes in the bucket -0.59 (n 12885, day-mean -0.02) | day-paired Δ +0.76 (-0.95 … +2.75) | halves ['-0.73 (n 24)', '+0.12 (n 19)'] | top day +19 of -15 | without top day -1.01 | months+ 3/8 | slip.20 -0.52
1 btc12h (-2, 0] n 184 / 64 d avg +0.06 day-CI (-0.44 … +0.59) | random minutes in the bucket -0.31 (n 57312, day-mean -0.09) | day-paired Δ +0.55 (-0.23 … +1.33) | halves ['+0.06 (n 93)', '+0.06 (n 91)'] | top day +11 of +11 | without top day -0.00 | months+ 7/11 | slip.20 -0.10
1 btc12h (0, 99] n 218 / 67 d avg -0.27 day-CI (-1.07 … +0.49) | random minutes in the bucket -0.42 (n 67439, day-mean -0.46) | day-paired Δ -0.32 (-0.96 … +0.38) | halves ['-0.65 (n 81)', '-0.04 (n 137)'] | top day +72 of -59 | without top day -0.71 | months+ 1/11 | slip.20 -0.44
1 btc24h (-99, -4] n 23 / 7 d avg +0.22 day-CI (-1.29 … +1.73) | random minutes in the bucket -0.31 (n 4448, day-mean -0.48) | day-paired Δ +0.79 (-1.64 … +3.32) | halves ['-0.41 (n 14)', '+1.21 (n 9)'] | top day +14 of +5 | without top day -0.60 | months+ 2/4 | slip.20 +0.06
1 btc24h (-4, -2] n 63 / 23 d avg -0.04 day-CI (-1.11 … +1.24) | random minutes in the bucket -0.37 (n 20112, day-mean +0.14) | day-paired Δ +0.94 (-0.42 … +2.36) | halves ['-1.01 (n 34)', '+1.10 (n 29)'] | top day +10 of -3 | without top day -0.20 | months+ 6/10 | slip.20 -0.20
1 btc24h (-2, 0] n 159 / 59 d avg -0.03 day-CI (-0.65 … +0.65) | random minutes in the bucket -0.25 (n 45863, day-mean -0.12) | day-paired Δ +0.28 (-0.52 … +1.14) | halves ['+0.19 (n 80)', '-0.24 (n 79)'] | top day +19 of -4 | without top day -0.15 | months+ 6/11 | slip.20 -0.19
1 btc24h (0, 99] n 200 / 60 d avg -0.31 day-CI (-1.19 … +0.49) | random minutes in the bucket -0.49 (n 67213, day-mean -0.52) | day-paired Δ -0.30 (-0.94 … +0.36) | halves ['-0.57 (n 70)', '-0.17 (n 130)'] | top day +72 of -62 | without top day -0.80 | months+ 3/11 | slip.20 -0.47
1 breadth (-1, 25] n 87 / 41 d avg -0.55 day-CI (-1.32 … +0.18) | random minutes in the bucket -0.34 (n 24006, day-mean -0.05) | day-paired Δ -0.26 (-1.24 … +0.82) | halves ['-0.97 (n 44)', '-0.12 (n 43)'] | top day +8 of -48 | without top day -0.77 | months+ 4/11 | slip.20 -0.72
1 breadth (25, 40] n 101 / 50 d avg -0.09 day-CI (-0.90 … +0.65) | random minutes in the bucket -0.38 (n 32715, day-mean -0.34) | day-paired Δ +0.06 (-0.73 … +0.92) | halves ['-0.23 (n 47)', '+0.02 (n 54)'] | top day +19 of -10 | without top day -0.31 | months+ 6/11 | slip.20 -0.26
1 breadth (40, 101] n 257 / 82 d avg -0.02 day-CI (-0.70 … +0.64) | random minutes in the bucket -0.40 (n 80915, day-mean -0.33) | day-paired Δ +0.13 (-0.49 … +0.78) | halves ['-0.11 (n 107)', '+0.04 (n 150)'] | top day +72 of -5 | without top day -0.35 | months+ 4/11 | slip.20 -0.18
```
## Winners versus losers (DESIGN = first half of the blocks, HOLDOUT = second half)
```

# W/L — ±0.2 % · V 0.35 layer all: n 6123, DESIGN 2430 / HOLDOUT 3693; net -0.33 / -0.14

[net · 1D] tests 117; DESIGN family p of the best 0.49; DESIGN 95 % null max |t| 5.8
  hour high½: DESIGN -0.62 vs -0.05 (n 1201, t -3.8, fam p 0.49) | HOLDOUT -0.46 vs +0.15 (n 1754, p 0.00)
  hour top20: DESIGN -0.80 vs -0.18 (n 578, t -3.6, fam p 0.53) | HOLDOUT -0.75 vs -0.04 (n 510, p 0.00)
  btc24h bot20: DESIGN +0.17 vs -0.46 (n 486, t +3.3, fam p 0.69) | HOLDOUT +0.91 vs -0.28 (n 444, p 0.02)
  sudden high½: DESIGN -0.55 vs -0.12 (n 1176, t -2.9, fam p 0.87) | HOLDOUT -0.15 vs -0.13 (n 1727, p 0.87)
  breadth top20: DESIGN -0.74 vs -0.23 (n 489, t -2.8, fam p 0.87) | HOLDOUT -0.37 vs -0.10 (n 484, p 0.32)
  btcema high½: DESIGN -0.54 vs -0.12 (n 1207, t -2.8, fam p 0.87) | HOLDOUT -0.17 vs -0.06 (n 2723, p 0.79)
  r4h >0: DESIGN -0.52 vs -0.11 (n 1307, t -2.8, fam p 0.87) | HOLDOUT -0.46 vs +0.21 (n 1933, p 0.00)
  r4h high½: DESIGN -0.52 vs -0.14 (n 1212, t -2.5, fam p 0.91) | HOLDOUT -0.46 vs +0.14 (n 1733, p 0.00)
  cells with mean net > 0 in BOTH halves: 2 of 117; best by the weaker half: [('btc24h bot20', np.float64(0.17125123759437738), np.float64(486.0), np.float64(0.9099316475482145), np.float64(444.0)), ('open15 top20', np.float64(0.029741299408454477), np.float64(488.0), np.float64(0.7266485396570326), np.float64(974.0))]

[net · 2D quadrants] tests 2516; DESIGN family p of the best 0.16; DESIGN 95 % null max |t| 5.7
  hour low ∧ open15 high: DESIGN +0.41 vs -0.55 (n 555, t +5.3, fam p 0.16) | HOLDOUT +0.31 vs -0.45 (n 1515, p 0.00)
  hour low ∧ btcema low: DESIGN +0.30 vs -0.56 (n 655, t +5.0, fam p 0.22) | HOLDOUT +0.53 vs -0.24 (n 501, p 0.02)
  hour low ∧ btc24h low: DESIGN +0.30 vs -0.55 (n 633, t +4.9, fam p 0.22) | HOLDOUT +0.61 vs -0.36 (n 846, p 0.00)
  btc1h low ∧ btcema low: DESIGN +0.31 vs -0.54 (n 609, t +4.9, fam p 0.22) | HOLDOUT +0.18 vs -0.20 (n 574, p 0.43)
  r4h low ∧ btcema low: DESIGN +0.26 vs -0.56 (n 667, t +4.8, fam p 0.22) | HOLDOUT +0.36 vs -0.24 (n 613, p 0.13)
  qv24 low ∧ hour low: DESIGN +0.27 vs -0.54 (n 626, t +4.7, fam p 0.24) | HOLDOUT +0.20 vs -0.27 (n 1049, p 0.02)
  r4h low ∧ hour low: DESIGN +0.26 vs -0.54 (n 645, t +4.7, fam p 0.29) | HOLDOUT +0.52 vs -0.40 (n 1048, p 0.00)
  hour high ∧ btc4h low: DESIGN -0.96 vs -0.15 (n 542, t -4.7, fam p 0.29) | HOLDOUT -0.14 vs -0.14 (n 731, p 1.00)
  cells with mean net > 0 in BOTH halves: 70 of 2516; best by the weaker half: [('ask low ∧ med high', np.float64(0.5871504614635049), np.float32(88.0), np.float64(1.1561507506918964), np.float32(164.0)), ('hour low ∧ open15 high', np.float64(0.4050841732035786), np.float32(555.0), np.float64(0.31037207659458455), np.float32(1515.0)), ('hour low ∧ btc24h low', np.float64(0.29834920323053604), np.float32(633.0), np.float64(0.6084995436796304), np.float32(846.0)), ('hour low ∧ btcema low', np.float64(0.29594514850681497), np.float32(655.0), np.float64(0.5267371854840253), np.float32(501.0)), ('r4h low ∧ btcema low', np.float64(0.264151296608398), np.float32(667.0), np.float64(0.3642615075870773), np.float32(613.0))]

[worked · 1D] tests 117; DESIGN family p of the best 0.00; DESIGN 95 % null max |t| 4.1
  btc24h bot20: DESIGN +0.86 vs +0.72 (n 486, t +7.3, fam p 0.00) | HOLDOUT +0.80 vs +0.72 (n 444, p 0.02)
  btc12h bot20: DESIGN +0.84 vs +0.72 (n 490, t +5.9, fam p 0.00) | HOLDOUT +0.80 vs +0.72 (n 452, p 0.02)
  open15 top20: DESIGN +0.83 vs +0.72 (n 488, t +5.5, fam p 0.00) | HOLDOUT +0.80 vs +0.71 (n 974, p 0.00)
  btcday bot20: DESIGN +0.82 vs +0.73 (n 486, t +4.6, fam p 0.00) | HOLDOUT +0.80 vs +0.73 (n 282, p 0.04)
  btcema high½: DESIGN +0.71 vs +0.78 (n 1207, t -4.3, fam p 0.04) | HOLDOUT +0.72 vs +0.76 (n 2723, p 0.11)
  btc4h bot20: DESIGN +0.81 vs +0.73 (n 500, t +4.3, fam p 0.04) | HOLDOUT +0.81 vs +0.72 (n 527, p 0.00)
  hour top20: DESIGN +0.68 vs +0.77 (n 578, t -4.0, fam p 0.09) | HOLDOUT +0.68 vs +0.74 (n 510, p 0.06)
  btc1h bot20: DESIGN +0.80 vs +0.73 (n 542, t +3.7, fam p 0.11) | HOLDOUT +0.80 vs +0.71 (n 740, p 0.02)

[worked · 2D quadrants] tests 2516; DESIGN family p of the best 0.00; DESIGN 95 % null max |t| 4.6
  btcday low ∧ btcema low: DESIGN +0.82 vs +0.72 (n 685, t +5.6, fam p 0.00) | HOLDOUT +0.82 vs +0.72 (n 460, p 0.00)
  btc1h low ∧ btcema low: DESIGN +0.82 vs +0.72 (n 609, t +5.5, fam p 0.00) | HOLDOUT +0.79 vs +0.72 (n 574, p 0.02)
  hour low ∧ btcema low: DESIGN +0.82 vs +0.72 (n 655, t +5.4, fam p 0.00) | HOLDOUT +0.77 vs +0.72 (n 501, p 0.11)
  wall low ∧ btcema low: DESIGN +0.82 vs +0.72 (n 596, t +5.4, fam p 0.00) | HOLDOUT +0.75 vs +0.73 (n 441, p 0.40)
  hour low ∧ open15 high: DESIGN +0.82 vs +0.72 (n 555, t +5.3, fam p 0.00) | HOLDOUT +0.76 vs +0.71 (n 1515, p 0.00)
  btc24h low ∧ btcema low: DESIGN +0.81 vs +0.72 (n 714, t +5.2, fam p 0.00) | HOLDOUT +0.79 vs +0.72 (n 591, p 0.00)
  btcema low ∧ breadth low: DESIGN +0.82 vs +0.72 (n 623, t +5.1, fam p 0.02) | HOLDOUT +0.79 vs +0.72 (n 465, p 0.02)
  r4h low ∧ btcema low: DESIGN +0.81 vs +0.72 (n 667, t +5.1, fam p 0.02) | HOLDOUT +0.79 vs +0.72 (n 613, p 0.00)

# W/L — ±1 % · V 0.35 layer all: n 445, DESIGN 198 / HOLDOUT 247; net -0.33 / +0.01

[net · 1D] tests 47; DESIGN family p of the best 0.40; DESIGN 95 % null max |t| 3.2
  rng60 high½: DESIGN -0.97 vs +0.32 (n 99, t -2.4, fam p 0.40) | HOLDOUT +0.58 vs -0.31 (n 88, p 0.11 ✗ sign)
  hole high½: DESIGN +0.25 vs -0.91 (n 99, t +2.2, fam p 0.56) | HOLDOUT -0.62 vs +0.60 (n 120, p 0.00 ✗ sign)
  btcema high½: DESIGN +0.21 vs -0.80 (n 92, t +1.9, fam p 0.79) | HOLDOUT -0.11 vs +0.57 (n 205, p 0.37 ✗ sign)
  sudden high½: DESIGN +0.18 vs -0.80 (n 95, t +1.8, fam p 0.81) | HOLDOUT -0.77 vs +0.41 (n 85, p 0.00 ✗ sign)
  buy5 high½: DESIGN -0.82 vs +0.16 (n 99, t -1.8, fam p 0.81) | HOLDOUT +0.16 vs -0.10 (n 103, p 0.63 ✗ sign)
  eat high½: DESIGN -0.77 vs +0.11 (n 99, t -1.6, fam p 0.98) | HOLDOUT +0.05 vs -0.01 (n 68, p 0.93 ✗ sign)
  qv60 high½: DESIGN -0.75 vs +0.09 (n 99, t -1.6, fam p 0.98) | HOLDOUT +0.70 vs -0.37 (n 87, p 0.02 ✗ sign)
  offhi high½: DESIGN +0.08 vs -0.74 (n 99, t +1.5, fam p 0.98) | HOLDOUT -0.46 vs +0.69 (n 147, p 0.09 ✗ sign)
  cells with mean net > 0 in BOTH halves: 1 of 47; best by the weaker half: [('breadth high½', np.float64(0.02811848993831364), np.float64(99.0), np.float64(0.08871676070960514), np.float64(133.0))]

[net · 2D quadrants] tests 302; DESIGN family p of the best 0.37; DESIGN 95 % null max |t| 3.6
  rng60 low ∧ hour low: DESIGN +0.74 vs -0.86 (n 66, t +2.8, fam p 0.37) | HOLDOUT -0.36 vs +0.29 (n 107, p 0.11 ✗ sign)
  eat high ∧ rng60 high: DESIGN -1.23 vs +0.27 (n 79, t -2.8, fam p 0.40) | HOLDOUT -0.42 vs +0.12 (n 51, p 0.33)
  hole low ∧ persist low: DESIGN -1.29 vs +0.15 (n 66, t -2.7, fam p 0.44) | HOLDOUT -0.24 vs +0.08 (n 57, p 0.61)
  hole high ∧ sudden high: DESIGN +0.78 vs -0.82 (n 61, t +2.7, fam p 0.49) | HOLDOUT -1.15 vs +0.35 (n 57, p 0.00 ✗ sign)
  rng60 high ∧ offhi low: DESIGN -1.21 vs +0.21 (n 75, t -2.6, fam p 0.51) | HOLDOUT +0.41 vs -0.15 (n 68, p 0.30 ✗ sign)
  rng60 high ∧ buy5 high: DESIGN -1.22 vs +0.17 (n 71, t -2.6, fam p 0.58) | HOLDOUT +0.50 vs -0.15 (n 60, p 0.28 ✗ sign)
  persist low ∧ offhi low: DESIGN -1.18 vs +0.18 (n 74, t -2.5, fam p 0.67) | HOLDOUT -0.46 vs +0.17 (n 63, p 0.37)
  persist low ∧ btcema low: DESIGN -1.11 vs +0.19 (n 79, t -2.5, fam p 0.77) | HOLDOUT +0.14 vs -0.01 (n 26, p 0.87 ✗ sign)
  cells with mean net > 0 in BOTH halves: 13 of 302; best by the weaker half: [('eat low ∧ hour low', np.float64(0.3777800127534528), np.float32(60.0), np.float64(0.2729785538006953), np.float32(129.0)), ('btc4h low ∧ btc12h low', np.float64(0.25732052767919666), np.float32(69.0), np.float64(0.23930778016320237), np.float32(63.0)), ('eat low ∧ btcday low', np.float64(0.1934550067190915), np.float32(61.0), np.float64(0.9731439596988153), np.float32(98.0)), ('bid high ∧ hour low', np.float64(0.19312603275533805), np.float32(60.0), np.float64(0.413428242694412), np.float32(94.0)), ('bid1 high ∧ hour low', np.float64(0.19312603275533805), np.float32(60.0), np.float64(0.413428242694412), np.float32(94.0))]

[worked · 1D] tests 47; DESIGN family p of the best 0.14; DESIGN 95 % null max |t| 3.5
  rng60 high½: DESIGN +0.60 vs +0.80 (n 99, t -3.2, fam p 0.14) | HOLDOUT +0.74 vs +0.67 (n 88, p 0.26 ✗ sign)
  hole high½: DESIGN +0.78 vs +0.62 (n 99, t +2.5, fam p 0.44) | HOLDOUT +0.69 vs +0.69 (n 120, p 1.00 ✗ sign)
  eat high½: DESIGN +0.62 vs +0.78 (n 99, t -2.5, fam p 0.44) | HOLDOUT +0.66 vs +0.70 (n 68, p 0.57)
  btc4h >0: DESIGN +0.62 vs +0.76 (n 87, t -2.0, fam p 0.56) | HOLDOUT +0.68 vs +0.70 (n 96, p 0.67)
  open15 bot20: DESIGN +0.61 vs +0.74 (n 69, t -1.9, fam p 0.72) | HOLDOUT +0.70 vs +0.69 (n 46, p 1.00 ✗ sign)
  buy5 high½: DESIGN +0.64 vs +0.76 (n 99, t -1.9, fam p 0.93) | HOLDOUT +0.68 vs +0.70 (n 103, p 0.83)
  qv5 high½: DESIGN +0.64 vs +0.76 (n 99, t -1.9, fam p 0.93) | HOLDOUT +0.70 vs +0.69 (n 109, p 0.89 ✗ sign)
  r15 >0: DESIGN +0.76 vs +0.64 (n 98, t +1.8, fam p 0.95) | HOLDOUT +0.67 vs +0.71 (n 114, p 0.35 ✗ sign)

[worked · 2D quadrants] tests 302; DESIGN family p of the best 0.21; DESIGN 95 % null max |t| 4.0
  rng60 high ∧ open15 low: DESIGN +0.53 vs +0.77 (n 62, t -3.3, fam p 0.21) | HOLDOUT +0.77 vs +0.68 (n 31, p 0.43 ✗ sign)
  rng60 low ∧ hour low: DESIGN +0.83 vs +0.63 (n 66, t +3.3, fam p 0.21) | HOLDOUT +0.64 vs +0.73 (n 107, p 0.17 ✗ sign)
  eat high ∧ rng60 high: DESIGN +0.57 vs +0.78 (n 79, t -3.1, fam p 0.30) | HOLDOUT +0.67 vs +0.70 (n 51, p 0.78)
  hole high ∧ buy5 low: DESIGN +0.83 vs +0.64 (n 60, t +3.1, fam p 0.35) | HOLDOUT +0.69 vs +0.69 (n 77, p 1.00 ✗ sign)
  rng60 high ∧ buy5 high: DESIGN +0.56 vs +0.77 (n 71, t -3.0, fam p 0.40) | HOLDOUT +0.72 vs +0.68 (n 60, p 0.83 ✗ sign)
  rng60 high ∧ qv5 high: DESIGN +0.57 vs +0.77 (n 72, t -2.9, fam p 0.47) | HOLDOUT +0.74 vs +0.68 (n 65, p 0.41 ✗ sign)
  hole high ∧ sudden high: DESIGN +0.82 vs +0.64 (n 61, t +2.8, fam p 0.51) | HOLDOUT +0.67 vs +0.70 (n 57, p 0.74 ✗ sign)
  eat low ∧ rng60 low: DESIGN +0.80 vs +0.63 (n 79, t +2.6, fam p 0.58) | HOLDOUT +0.67 vs +0.72 (n 142, p 0.41 ✗ sign)
```
## Reading
- Pass marks: avg > 0 with CI > 0 — none · Δ vs random CI > 0 — none on any "all" row · Kelly at floor > 0 — none · ≥ 6 of the months positive — only ±1 % NON-FRENZY (6/11; it fails every other mark) · slip 0.20 still > 0 — none.
- No net separator passes: 1D family p 0.49 / 0.40, 2D 0.16 / 0.37 (2 of 117 1D and 70 of 2,516 2D cells are positive in both halves; chance level for this search). On ±1 % most of the best cells change sign between halves.
- WORKED label (+1 % before −3 %): BTC-fall variables and many openers in 15 min separate on ±0.2 % (DESIGN family p 0.00, several cells hold in HOLDOUT), and the sleeve reaches +1 % before the stop more often than random minutes in the same BTC bucket: all 73.7 % vs 68.5 % (day-paired +3.6 pts, SE 1.1) · BTC 4 h ≤ −1: 81.5 vs 72.3 (+8.7, SE 2.3) · BTC 1 h ≤ −0.5: 79.9 vs 72.8 (+8.4, SE 2.4) · BTC 4 h ≤ −2: 87.7 vs 77.2 (+3.6, SE 5.5, not separable). It does not turn into net: the losses after reaching +1 % outweigh it (TP 5 / stop 3).
- Hour of day (late UTC worse) keeps its sign in HOLDOUT but fails the DESIGN family test (0.49): not a candidate.
- Recommendation: do not build. The frozen recorder line (PREREG Addendum 16) may still be read on its HOLDOUT on 2026-12-10, alert-only, with a low prior.

# Follow-up: deep vacuum (PREREG Addendum 2) and the BTC-fall confirmation (Addendum 3), 2026-11-30
**Deep vacuum, all market states: near zero after costs** (2,463 trades · +0.11 · −0.05 at slip 0.20; recorder-like 819 · +0.01). Parity: 14 of the 20 seen trades recalled by V, 8 by D.
**BTC 4 h ≤ −2 %, discovery days (post-hoc): 238 trades · 19 days · +1.39, family p 0.075.**
**Confirmation, 62 fall days never read before (trades on 30; 61 days with data — 2026-10-08 is missing at Binance; 25 of the 62 partly on disk as warm-up / path days but no signal or outcome had been computed on them; frozen rule, pass marks written before the download): 🔴 FAIL, 1 of 6.** Parity of the test code against the discovery rows on 4 days: 598 compared, 0 differ.
```
days loaded 61

PRIMARY D · ALL · b4 ≤ −2: 831 · 30 d · 40% (BE 42%) · -0.15 CI -1.22 … +0.93 · Kelly floor -0.08 · coins 330
  day + 19/30 = 63% · day-mean +0.56 · random bucket -0.42 (n 7650; day-mean +0.37) · paired Δ +0.60 (-0.34 … +1.50)
  slip .20 -0.32 · without best day -0.39 · best day +166 of -126 · first 5 slots 158 · 39% · -0.32 (CI -0.99 … +0.41)
m         01      02    03    04      06   07    09      10     11
size  257.00  217.00  11.0  2.00  159.00  2.0  5.00  156.00  22.00
mean    0.37   -1.62  -0.1  3.34    1.17  0.8  1.49   -0.38  -0.53
{'count': 30.0, 'mean': -4.2, 'std': 76.5, 'min': -224.6, '25%': -4.6, '50%': 1.6, '75%': 6.2, 'max': 165.6}

neighbour b4 ≤ −1.5: 925 · 44 d · 39% (BE 42%) · -0.23 CI -1.23 … +0.82 · Kelly floor -0.10 · coins 351
  day + 23/44 = 52% · day-mean +0.41 · random bucket -0.27 (n 13596; day-mean +0.07) · paired Δ +0.40 (-0.37 … +1.19)
  slip .20 -0.39 · without best day -0.44 · best day +159 of -211 · first 5 slots 227 · 37% · -0.38 (CI -0.91 … +0.27)

neighbour b4 ≤ −3: 657 · 13 d · 37% (BE 41%) · -0.33 CI -1.76 … +0.71 · Kelly floor -0.12 · coins 282
  day + 6/13 = 46% · day-mean +0.01 · random bucket -0.21 (n 2359; day-mean +0.29) · paired Δ -0.04 (-1.36 … +1.28)
  slip .20 -0.50 · without best day -0.66 · best day +169 of -217 · first 5 slots 89 · 36% · -0.47 (CI -1.36 … +0.49)

rest of the same days (b4 > −2): 1698 · 61 d · 35% (BE 42%) · -0.54 CI -1.04 … +0.03 · Kelly floor -0.16 · coins 495
  day + 24/61 = 39% · day-mean -0.39 · random bucket -0.73 (n 95063; day-mean -0.77) · paired Δ +0.38 (+0.03 … +0.72)
  slip .20 -0.71 · without best day -0.73 · best day +265 of -910 · first 5 slots 956 · 36% · -0.43 (CI -0.76 … -0.13)
TOP 50 (prior-day volume): 176 · 17 d · 41% · -0.02
rest: 655 · 29 d · 40% · -0.19
hot-like (24 h volume ≥ $5M and up ≥ 10 % in 24 h, or top 15 volume): 63 · 13 d · 38% · -0.29
```
Marks: average > 0 with CI > 0 — fail (−0.15) · paired Δ vs same-bucket random CI > 0 — fail (+0.60, −0.34 … +1.50) · ≥ 60 % days positive — pass (63 %) · slip 0.20 > 0 — fail (−0.32) · > 0 without the best day — fail (−0.39) · first 5 slots > 0 — fail (−0.32). Pooled discovery + confirmation: 1,069 trades · 44 % · +0.19 (10 of the 19 discovery days touch a confirmation day, paths overlap — not independent). Day-weighted, the confirmation is positive (day-mean +0.56, paired Δ +0.60, CI spans 0; pooled day-mean +1.17): the trade average fails because six days hold 82 % of the trades. The first-5-slots mark fails under every same-minute tie order (−0.75 … −0.08). Deviations from Addendum 3 (no pass mark): RECORDER-LIKE became hot-like, TOP 50 uses prior-day volume, controls come only from coins with an opener that day. The months-positive mark is read over 11 months. The 598 / 598 parity run is a one-off. Days cluster: 10-29 94 · −2.4 vs the discovery day 10-30 133 · +1.6 (the same fall, opposite result); six days hold 680 of the 831 trades. Verdict: the sleeve is closed; only the frozen recorder line (PREREG Addendum 16) may be read on its HOLDOUT on 2026-12-10, alert-only.
