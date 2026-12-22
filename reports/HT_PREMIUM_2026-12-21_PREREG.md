# HT_PREMIUM — futures trading below spot (premium index) on WILLY_HT fills (PREREG, written 2026-12-21 before any number)

Operator 12-21 (EDENUSDT HT): "i see that EDENUSDT paid funding … isnt that a signal that shorts are increasing?" → "pre-register the premium check".
Only data availability was checked before writing this (Binance premiumIndexKlines 5m exist for the oldest master fill 2026-10-30 and the oldest
backtest fill 2025-02-03); no outcome was read.

## What EDEN showed (the motivating case — in no leg)
The futures price sat below the spot index all morning; the gap widened from −0.05 % (05:00 UTC) to −0.85 % at the entry (06:30) and **−1.23 % at
07:40, next to the price top**, while open interest rose $1.25M. The long RECEIVED +$23.48 funding at 08:00 (−0.325 %).

## Prior (not repeated)
| what | where | verdict |
|---|---|---|
| Funding at t / funding received as an in-trade exit (HT / FB / EXH) | STATE_EXIT 11-21 | 0 survivors |
| Funding skip / budget / time stop / net TP-SL | DL 616 | refuted |
| Frenzy longs exempt from the funding guard | DL 662 | negative funding on a long = squeeze fuel |
| Crowded longs (positive funding, rising) at entry | DL 580 CROWDED_LONGS · DL 772 crowded pause | observe · FAIL |
| HT W/L on every entry_* stamp incl. entry_funding_rate | DL 798 | nothing |
**New here:** the premium index itself (futures vs spot, 5m) — its level at entry, and its widening AFTER entry as an exit. Funding is a 4-hour
average of it, clamped; the premium moves in minutes. Not tested before on any sleeve.

## Theory
A spike bought in spot while futures traders sell against it (futures well below spot) has no futures buyers to carry it the last part of the way;
when the gap WIDENS while the price is still up, futures sellers are adding into the rise (OI up) — the top is near. Counter-theory (DL 662): a deep
discount means crowded shorts paying longs — squeeze fuel, so the trade runs. The data decide which side wins; both directions are reported.

## Data
Real: the 45 fills of reports/HT_WILLY_EXIT_2026-12-21_data/fills.csv (HT_LOSERS_CROWD2D cohort on the 12-21 export: master 13 + batch 32);
EDEN reported apart. Backtest (only if part B passes on real fills): HT_DELAY's 336 crash-kept fills. Premium = close of Binance
`premiumIndexKlines` 5m, in %. 1m price bars = the HT_DELAY cache. Weight-guarded fetch (≤ 900 / min), cached under reports/HT_PREMIUM_2026-12-21_data/.

## Part A — entry read (known at entry; descriptive, decides nothing alone)
P0 = premium of the last 5m bar CLOSED before the entry minute. Winners (today's exit booked > 0) vs losers: medians, rank AUC, and the split
P0 ≤ −0.5 % vs > −0.5 % (N · WR · %/fill), per block. A Part A lead goes to the backtest only through its own later PREREG.

## Part B — in-trade exit (primary, frozen)
Walk today's exit (TP +6 / stop −4 / 24 h, net-exact as HT_WILLY_EXIT). At every 5m close after the entry (bar closes strictly after the entry
minute): if the premium close ≤ **−1.00 %** and neither TP nor stop has printed → sell at the close of the 1m bar ending at that time (taker
0.05 + 0.10 slip). No P&L condition.
Sensitivity (shown, never decides): threshold −0.50 / −0.75 / −1.00 / −1.50 % · widening version (premium ≤ P0 − 0.30 pts) · each with "only when net ≥ +1 %".

## Pass bar (Part B → backtest step; else NO CHANGE)
Δ (rule − today) %/fill > 0 in master AND batch, each still > 0 without its best fill; shown with saved stops / cut TPs, DCR, max DD, worst day,
leave-one-out. Backtest step bar (frozen now): Δ > 0 in BT 2025 and BT 2026, > 0 without the best 3, day-block 95 % lower bound > 0.
