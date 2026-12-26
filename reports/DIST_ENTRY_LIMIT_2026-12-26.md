# DIST_ENTRY_LIMIT — how to solve the DIST entry cost (2026-12-26, research only) — NO CHANGE
**Question (operator):** the short fills 0.92 % under the signal price on average (6 live trades; 0.53 % on all 35 kept real trades). How do we solve it?
**Method:** reports/DIST_ENTRY_LIMIT_2026-12-26_PREREG.md · scripts/DIST_ENTRY_LIMIT_2026-12-26.py. Replay check: 29 comparable real trades +0.56 vs +0.57 booked
(not comparable: 4 trail-era exits, DIA's mark-price stop, one manual close kept as information).

**1. The cost did not change the results.** Same 35 trades entered at the signal price instead: +1.94 vs +2.00 %/trade at the real price (the signal entry pays the
modelled slip), the same outcome on 35 of 35. Target and stop are a % of our own fill, so both move with it; only trades that end on the 24 h limit keep the
difference (RVN, BABY ≈ 0.5 pt). The claim made earlier the same day (entering at the signal price ≈ +0.4 instead of −0.53 %) was wrong.
**2. Being much later does cost:** one minute later +0.79 vs +2.00 on the real trades, +0.69 vs +1.01 on the backtest (+0.52 vs +1.03 from 2025-07).

| | real 35, per signal | backtest 1,465, per signal |
|---|---|---|
| today / at the close | +2.00 | +1.01 |
| limit at the signal price, 5 min, else no trade | +0.18 | +0.33 |
| … 15 min, else no trade | +0.22 | +0.32 |
| … 60 min, else no trade | +0.50 | +0.28 |
| limit at the signal price, 5 min, else sell at market | +1.50 | +0.48 |
| limit 0.3 % under, 5 min, else no trade | −0.43 | +0.08 |
| skip when > 0.5 % under | +1.38 (skipped trades +1.54) | no seconds in the data (1 min proxy: skipped +0.77 vs kept +0.64) |
| skip when > 1.0 % under | +1.47 (skipped trades +2.64) | proxy: skipped +0.81 vs kept +0.65 |

**3. Why:** the trades that never come back to the signal price are the good ones; a limit misses them and keeps the losers. None of the 12 limits passes in both periods (one does before 2025-07: signal price, 5 min, else market); none passes
the half-year rule. Both skips throw away trades better than average.
**Limits:** 35 real trades; 1m bars; no funding; the backtest cannot see seconds, so today's ≈ 11 s delay is bracketed by the close and + 1 min.
**Verdict:** keep the market entry and its speed. The watch line "entry cost > 0.5 % over 10 trades" is retired; what stays is the delay itself (tell the operator if the
median `entry_order_lag_s` rises above 15 s; today 11–12 s).
