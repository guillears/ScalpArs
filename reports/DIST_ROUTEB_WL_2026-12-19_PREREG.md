# DIST winners vs losers with Route B order flow — PRE-REGISTRATION (2026-12-19, before any outcome join)

**Ask (operator, 12-19):** "use route b data to see if adds something over loosers vs winners" (with the DIST W/L re-do on the current batch).

## Prior-study check
| What | DL | Verdict | Same? |
|---|---|---|---|
| DIST Route B first look, 2 losers | 602 | nothing (N = 2) | superseded |
| S2-b DIST into a thin full-book ask (weekly scan) | 725 → 782 | CONTRADICTED on HOLDOUT, closed | one feature family (thin ask) |
| DIST order-flow EXIT triggers | 746 | 0 / 6 pass | exit side, not entry |
| EXH order flow at the signal, 4 mechanisms / 8 features | 771 | NOTHING | same features, other sleeve |
| DIST entry needs book / tape at the signal | 767 | open angle | **this study** |

## Cohort
Real DISTRIBUTION_SHORT fills of the current batch kept on today's filters (the 27 of DIST_WL_2026-12-19), opened after the Route B recorder start (2026-11-19 23:30 UTC). The outcome is booked net %. No blocked-signal pricing (DIST has no blocked-row pricer): real fills only.

## Features (frozen, identical to DL 771's EXH set: scripts/EXH_ROUTEB_FLOW_2026-12-17.py `features`, 30 min before entry, same lag rules)
Each feature has its loser side fixed by the short-sleeve theory:
- **M1 squeeze building:** short-liquidation share 15 min (hi loses) · taker-buy acceleration 5 vs 30 min (hi loses).
- **M2 sellers in control:** taker-sell share 15 min (lo loses) · ask share of depth within 0.5 % (lo loses).
- **M3 thin ask side:** cost to buy $10k (hi loses) · ask / bid $ within 1 % (lo loses).
- **M4 crowd adding longs:** OI change 30 min (lo loses) · top-trader position ratio change 30 min (lo loses).

## Tests and verdict
- Median and tercile splits = 16 tests. Day-clustered t. Family bar = 95th percentile of the max loser-side t over 2,000 within-day shuffles.
- **OBSERVE candidate** only if a test passes the family bar AND: both halves (split 12-04) agree · ≥ 8 days, no day ≥ 50 % of the loss · losers on the loser side are not slower than other losers.
- No backtest exists for book data before 11-19, so the best possible verdict is an observe line. Otherwise **NOTHING**.
- Reversed-sign results are information only.
