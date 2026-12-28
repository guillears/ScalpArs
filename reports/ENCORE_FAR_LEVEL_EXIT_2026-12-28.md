# ENCORE: another exit when the breakeven level is above the last X days' high (2026-12-28) — fixed TPs fail; one lead (lock +15 -> +5), not armed
Pre-registration: ENCORE_FAR_LEVEL_EXIT_2026-12-28_PREREG.md. 151 trades, parity 0.0 with today's exit; size 0.5 x 5x; the other trades keep today's exit. Main group X = 90 days (never reached included): 68 trades.
| Exit in the group | Avg % (today +6.79) | WR (today 38 %) | Change by era | Without best 3 changes | %/day (today +0.43, DD -38) |
|---|---|---|---|---|---|
| TP +10 | +3.79 | 63 % | +1.8 / -1.3 / -16.3 | -4.1 | +0.40, -18 |
| TP +15 | +4.24 | 51 % | +4.2 / -2.0 / -17.4 | -3.8 | +0.40, -23 |
| TP +20 | +4.74 | 44 % | +4.1 / -0.9 / -16.9 | -3.4 | +0.41, -25 |
| TP +25 | +4.74 | 40 % | +1.8 / +0.3 / -15.0 | -3.3 | +0.41, -29 |
| TP at the 90-day high | +5.97 | 41 % | +0.8 / -0.7 / -4.5 | -1.6 | +0.41, -38 |
| Trail 3 / 2 x ATR | +5.81 / +1.93 | 44 / 40 % | fail | -1.6 / -5.9 | +0.41 / +0.35 |
| Lock +10 -> 0 | +6.20 | 43 % | -0.6 / +1.3 / -4.8 | -1.1 | +0.42, -28 |
| **Lock +15 -> +5** | **+7.96** | **51 %** | **+2.5 / +0.2 / +0.7** | **+0.5** | **+0.46, -27** |
- Only passing cell of 27. The same 27-cell search on 1,000 shuffles of the level age finds a passing cell in 18 % (this lock in 6 %) → above a 10 % luck bar.
- Neighbours: arm +15 … +20 with a stop at +3 … +10 all positive in total (0 at +20 → 0 after the best 3); arm +10 / +12 fails (it cuts a 2026 giant by 162-166 points). X = 60 / 120 / 180: +1.13 / +0.97 / +1.00; X = 30 fails (2025 -0.4). On trades with a level seen in the last 90 days the same lock costs -3.95 per trade.
- 16 of 68 trades change: 13 better, 3 worse. 0.5 % worse fills: +1.05. B28 and live: 0 trades change (SKYAI's best was +1.5 %, so no profit exit could have helped).

# Addendum: real ticks (lock +15 -> +5, X = 90) — HOLDS
Binance aggTrades for the exit minutes of the 16 changed trades and for the 3 trades whose first +15 minute also touched +5.
- The order inside the minute was right in 3 of 3 (OGN, DIA, FHE): the fall to +5 never came after +15 in the same minute. FHE's exit is the same with and without the lock.
| Sold after the touch | Group avg | WR | Change per trade | Without best 3 | 2021-24 / 2025 / 2026 | %/day, max DD |
|---|---|---|---|---|---|---|
| 1m study | +7.96 | 51 % | +1.17 | +0.53 | +2.5 / +0.2 / +0.7 | +0.456, -27 |
| ticks, at once | +7.95 | 51 % | +1.17 | +0.53 | +2.5 / +0.2 / +0.7 | +0.456, -27 |
| ticks, 2 s later | +8.09 | 51 % | +1.30 | +0.66 | +2.5 / +0.4 / +0.8 | +0.459, -27 |
| ticks, 8 s later | +8.10 | 51 % | +1.32 | +0.66 | +2.5 / +0.4 / +0.9 | +0.459, -27 |
- Worst single fill 2 s late: TRB +0.9 instead of +4.9. No other ENCORE signal on the same coin came between the earlier exit and today's exit (0 of 16); HT / WILLY signals in that gap were not checked.
- Still open: the 18 % search luck, 16 changed trades, no real trade changed.
