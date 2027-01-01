# Watchlist + winners vs losers, B28 + B29 (WILLY: whole master), 2026-12-31, research only, NO CHANGE

Trades on today's filters, exits and sizes (reports/B28_ / B29_TODAY_STACK_CF.csv, MASTER_POOL_stacked.csv). Backtest 2025-02 -> 2026-11.
Search: every entry stamp with >= 80-90 % coverage (76-109 per sleeve), quartile / tercile / median / sign cuts, 1D + every pair, against shuffled results;
then the same 17-20 readings rebuilt on the backtest, zones that lose in BOTH, day-block shuffles. ENCORE (6 real trades): the joint search only.

| Sleeve | Real trades | Luck p 1D / 2D | Luck p, real + backtest together |
|---|---|---|---|
| HT | 34 | 0.55 / 0.82 | 0.16 |
| WILLY | 32 (2 losers) | 0.16 / 0.35 | 0.02 |
| EXH | 56 | 0.26 / 0.65 | done 12-29 (0.52 / 0.60) |
| DIST | 32 | 0.18 / 0.43 | 0.33 |
| ENCORE | 6 | too few | nothing |

Recent splits against the backtest (skipped trades: count, win rate, average):
- **HT, market > 33.65 % bearish and EMA5-20 gap > 2.1 %:** B28 9, 33 %, -0.73 / B29 3, 0 %, -3.50; backtest 94, 51 %, +1.06, the better half. REFUTED.
- **HT, 24 h volume < $130M and EMA50 up < 1.5 % in the last hour:** backtest 51, 25 %, -1.62, below the rest in 4 of 4 half-years; HT +0.12 -> +0.32 %/day, DD -64 -> -32;
  account +2.75 -> +2.94. B28 5, 40 %, -0.06; B29 0. Frozen on 732 refused HT signals (one per coin per day): 213, 34 %, -0.57 vs -0.40, p 0.34 -> independent check FAILS.
- **WILLY, BTC 5m ADX > 25 and coin EMA13-50 gap < 5 %:** backtest 151, 56 %, -0.60; WILLY -0.03 -> +0.10 %/day, DD -74 -> -54; account +2.75 -> +2.87.
  Master before B28 5, 60 %, -1.26 (both WILLY losers); B28 1, +0.18; B29 0. One of four sleeves searched (p 0.02 x 4), and HT, the same entry, goes the other way (48 %, +0.73 vs +0.20).
- **EXH, ETH up > 0.1 % in the last 5 minutes:** B28 8, 25 %, -2.59 / B29 4, 0 %, -5.38; backtest 152, 62 %, +1.54 (skipping costs 0.20 %/day). REFUTED again (first 12-29).
- **EXH on weekdays:** B28 26, +0.76 / B29 13, -1.29; backtest 631, 58 %, +1.14, profitable. Not a filter.
- **DIST, 5m ATR < 3.2 %:** B28 9, 22 %, -1.66 / B29 1, -4.37; backtest 500, 41 %, +0.88, profitable: DIST +0.91 -> +0.56 %/day. Not a filter.

Limits: B28 + B29 also shaped most December rules. The account line uses 4 slots, first come first served, without ENCORE_SHORT or EXH_REVERSAL, so its +2.75 is not the
+2.90 baseline of DL 868. Order book, tape and crowding ratios not re-read. B29's 1-minute prices are not in the caches (Binance refuses this location), so TP shadows stop at 12-29.

Deep dive on the HT and WILLY leads: reports/HT_WILLY_LEADS_2026-12-31.md (WILLY dropped, HT not armed).
