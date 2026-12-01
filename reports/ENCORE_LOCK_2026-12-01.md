# ENCORE: winners vs losers again, the +15 → +5 lock, size 0.3 (2026-12-01, DECISION_LOG 681)
PREREG: reports/ENCORE_OOS_2026-12-01_PREREG.md Addenda 4–6. Scripts ENCORE_WL2 / ENCORE_BELOCK / ENCORE_LOCK_RISK _2026-12-01.py. Rows: ≥ $130M re-buys after the CHURN skip, exit 5 × ATR(1h), −10 net, 5 days.

## 1. What separates winners from losers (labels the first study skipped)
9,855 zones per label (72 variables, every pair), found on 2025–26 (146), frozen 20 per label, confirmed once on 2021–24 (357):
| Label | 2025–26 luck p | same sign on 2021–24 | best p |
|---|---|---|---|
| REACH (best before −10) | 0.57 | 4 / 20 | 0.93 |
| WORKED (≥ +20 before −10) | 0.91 | 6 / 20 | 0.58 |
| WIN (booked > 0) | 0.63 | 10 / 20 | 0.52 |

**Nothing beyond CHURN (DL 677).** 2025–26 lines reverse on 2021–24: funding > 0.005 % +18.9 vs +4.9 → +0.3 vs +3.9 · 1 h EMA20 − EMA50 > 7.8 % +16.2 vs +5.9 → +1.1 vs +2.6.
Limits: 146 trades see only a very strong separator (|t| ≈ 4 needed). NOT TESTED: last result of the same coin (40 % coverage, dropped — Addendum 4 deviation), order book, liquidations, news / listings, spot volume, unlocks, alt breadth. The market-count variables
(hot24, n7, n30) count R < 1 setups on 2021–24 only, so their cuts are different zones there; cont7 counts unreadable setups as no touch.
**Loser paths** (best before the 5 × ATR exit): 2025–26 97: < +3 23 % · +3–10 31 % · ≥ +10 46 %; 2021–24 224: 30 / 37 / 32 %. Winners keep 49 % / 44 % of their best.

## 2. Lock: stop at +5 net once an earlier minute reached +15 (two books, one position per coin under each exit)
| | WR | avg | DCR at 24 % per trade | max DD | losing streak |
|---|---|---|---|---|---|
| 2025–26 turnover ≥ 1, 109 | 33 → 51 % | +10.40 → +10.47 | +0.318 → +0.330 | −17.5 → −17.2 % | 10 → 5 |
| 2025–26 + unknown, 139 | 33 → 51 % | +8.63 → +8.90 | +0.335 → +0.360 | −29 → −20 % | 9 → 5 |
| 2021–24 turnover ≥ 1, 48 | 50 → 67 % | +6.52 → +8.56 | +0.066 → +0.088 | −11 → −6 % | 7 → 3 |
| 2021–24 + unknown, 158 → 160 | 41 → 52 % | +2.41 → +3.37 | +0.069 → +0.103 | −21 → −15 % | 10 → 5 |

- As an edge: none of 11 cells passes (best 2021–24 p 0.49). As a risk rule it passes the pre-set rule, **but 2025–26's equal return is ONE re-buy**: the lock sells FHE 01-15 (+161.7 → +4.9), the freed coin is re-bought 01-17 for +158.7.
  Same cases paired (no extra re-buy): 2025–26 Δ −1.30 (DCR −9.8 %) / −0.80, 2021–24 Δ +2.04 / +1.01. Without that re-buy +10.40 → +9.11.
- Cut giants: FHE −157, AKE −76, EVAA −60. Real (kept ≥ $130M, after CHURN, 8 closed): 3 → 4 wins, avg +19.2 → +11.6 (AKE +81 → +5); EVAA 11-29 still open survives it.
- 1m order: 0 arming minutes also hit the stop; 12 also touch the floor — all 12 sold at the floor = 2025–26 +9.85 (paired DCR −17 %, outside the rule), 2021–24 +3.01. Extra lock slippage 0.5 %: +10.30 / +3.23, and 2025–26 DD no longer better. 2021–24 is robust, 2025–26 is not.
- 10-day-block bootstrap P(ΔDCR > 0) 2025–26 0.63 / 0.69, 2021–24 1.00 / 0.98. Drawdown is closed trades only.
**Verdict: no exit change; ENCORE_LOCK observe line** (scripts/scout_ht_encore130_677.py). Its frozen rule, rolled over old trades, passes 55 % / 62 % of 30-case windows in 2025–26 and 100 % / 62 % in 2021–24 (overlapping) — weak by nature.

## 3. Size 0.2 → 0.3 (operator; closed trades)
| | 0.2 | 0.3 | 0.5 |
|---|---|---|---|
| 2025–26: DCR · DD | +0.32 · −18 % | +0.43 · −25 % | +0.61 · −39 % |
| 2021–24 + unknown | +0.07 · −21 % | +0.10 · −30 % | +0.13 · −45 % |
| 2021–24, winners cut 40 % | −0.02 · −34 % | −0.03 · −48 % | −0.07 · −69 % |

Kelly share at the 95 % WR floor: 2025–26 160 % (91 % with the average win without the best 3), 2021–24 60 % (< 0 without the best 3). 0.3 = 36 % of the account, a −10 stop ≈ 3.7 % (as HT), 3 at once ≈ −11 %.
**How rare the giants are (booked, after CHURN):** ≥ +100 % 6 of 115 in 22 months (one per 3.7 months: BANANAS31, FHE × 2, POWER, BR, AKE), 1 of 163 in 2021–24 (37 months); ≥ +30 % one per month / 3.3 months. Largest +309 % (BR). EVAA 11-29 at about +420–450 open is beyond everything tested.
