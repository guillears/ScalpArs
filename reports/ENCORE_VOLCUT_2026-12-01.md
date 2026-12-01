# ENCORE's $130M volume floor: special or handpicked? (2026-12-01, DECISION_LOG 680; research only, no bot change)
**Question (operator):** "130M was handpicked? really tested? why not 100M? 80M? or 150M?"
**How $130M was chosen:** the median 24 h volume of the 2025–26 re-buys, set AFTER volume had separated winners from losers (about 60 variables, family p 0.11) — post-hoc, and the peak of the grid.
**Method:** scripts/ENCORE_VOLCUT_2026-12-01.py — same machine, exit 5 × ATR(1h), −10 net stop, 5 days, one position per coin, CHURN skip at every level. Rule set before the numbers: another floor
replaces $130M only if it is better on 2025–26 AND 2021–24 (average and average without best 3). Parity: the $130M rows reproduce DL 677 exactly (109 · +10.40, 48 · +6.52, 158 · +2.41).

| Floor | 2025–26 turnover ≥ 1: N · avg · w/o best 3 | DCR · max DD (24 % per trade, closed trades, no cap on concurrent positions) | 2021–24 turnover ≥ 1 or unknown: N · avg · w/o best 3 | DCR · DD |
|---|---|---|---|---|
| none | 208 · +3.87 · +0.81 | +0.20 · −50 % | 211 · +0.98 · −0.35 | +0.03 · −38 % |
| $50M | 176 · +5.37 · +1.77 | +0.25 · −33 % | 200 · +1.11 · −0.30 | +0.03 · −36 % |
| $80M | 139 · +7.83 · +3.30 | +0.30 · −28 % | 176 · +1.69 · +0.10 | +0.05 · −24 % |
| $100M | 120 · +9.05 · +3.82 | +0.30 · −22 % | 167 · +2.11 · +0.44 | +0.06 · −21 % |
| **$130M** | 109 · +10.40 · +4.66 | +0.32 · −18 % | 158 · +2.41 · +0.65 | +0.07 · −21 % |
| $150M | 99 · +7.56 · +3.07 | +0.21 · −18 % | 151 · +2.77 · +0.93 | +0.08 · −18 % |
| $200M | 78 · +7.08 · +2.05 | +0.16 · −13 % | 124 · +2.89 · +0.64 | +0.07 · −22 % |
| $300M | 47 · +5.41 · −2.35 | +0.07 · −21 % | 92 · +3.10 · +0.33 | +0.05 · −24 % |

2021–24 turnover ≥ 1 with today's supply has only 1 of 49 trades under $130M: it cannot test the cut (100 / 130 / 150M identical, 48 · +6.52).

| Band | 2025–26 | 2021–24 (+ unknown) |
|---|---|---|
| $50–80M | 37 · −3.87 | 24 · −3.16 |
| $80–100M | 19 · +0.07 (w/o 3 −5.8) | 9 · −6.13 |
| $100–130M | 11 · −4.24 | 9 · −3.06 |
| $130–150M | 10 · +38.45 (w/o 3 −1.41) | 7 · −5.38 |
| $80–130M together, CHURN not removed | 56 · 23 % · −4.03 (w/o 3 −6.3) | 28 · 29 % · −2.79 (−4.8) |
| $80–130M together, after the CHURN skip | 30 · 27 % · −1.51 | 18 · 22 % · −4.59 |

**The peak is one trade:** BR 2026-09-16 (+309 %, $130.5M, just inside). Without it $130M = about +7.6, the level of $150M (+7.56).
**Luck (max over the floors):** 5 × ATR 2025–26 p 0.025 (turnover ≥ 1) / 0.003 (+ unknown), 2021–24 0.07; one position per coin; per-trade shuffle (clustered days → optimistic), not counting the ~60 variables (0.11).
**Real HT +10 % re-buys (before the CHURN skip; today's filters flag = 'kept'):** HT fills < $130M 13 · 0 wins · −8.4 (kept 6 · 0 wins) · ≥ $130M closed 10 · 3 wins · +13.1, plus EVAA 11-29 still OPEN (marked +448 in this run, +419 in the other). HT-refused < $130M 9 · 1 win · −8.4
(some still open when priced) · ≥ $130M 1 · −10.1.
**Verdict: keep $130M.** No level is better on both periods ($150M wins 2021–24, loses 2025–26); under $130M the added trades lose or are flat in both periods ($80–100M: same DCR ± 0.02, deeper drawdown). Read the 2025–26 level as about +7.6, before the 30–50 % haircut.
**Watch line ENCORE_LOW (DL 680):** $80M ≤ volume < $130M, 5 × ATR decides, in scripts/scout_ht_encore130_677.py.
Limits: below $130M the CHURN skip is rebuilt from 1 h klines (agrees on 96 % of the ≥ $130M rows; a first version divided by the 7 days BEFORE the 24 h and skipped too much below $130M — found in review, re-run, verdict unchanged); HT's REAL in-sample fills; survivors (P1); one market.
