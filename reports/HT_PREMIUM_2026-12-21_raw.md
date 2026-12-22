# HT_PREMIUM 2026-12-21 — raw (pre-registration: reports/HT_PREMIUM_2026-12-21_PREREG.md)

**N reconcile:** fills 45 → priced 45 (master 13 · batch 32); no premium / price data: none
**Parity (today walk vs booked):** same sign 100% · mean gap -0.07

## Part A — premium at entry, winners vs losers (today's exit)

| block | winners N · median P0 | losers N · median P0 | AUC (P0 higher = winner) | P0 ≤ −0.5 % | P0 > −0.5 % |
|---|---|---|---|---|---|
| master | 11 · +0.000 | 2 · -1.164 | nan | 2 · 50% · +0.95 | 11 · 91% · +5.08 |
| batch | 19 · -0.030 | 13 · +0.000 | 0.46 | 8 · 62% · +2.21 | 24 · 58% · +1.79 |
| batch w/o EDEN | 19 · -0.030 | 12 · +0.000 | 0.43 | 7 · 71% · +3.11 | 24 · 58% · +1.79 |
| both | 30 · -0.009 | 15 · +0.000 | 0.49 | 10 · 60% · +1.96 | 35 · 69% · +2.83 |

Other entry-time premium reads (both blocks, AUC higher value = winner): P0 0.49 · P1h 0.56 · dP_pre 0.51

Descriptive only (AFTER entry — not usable at entry): median of the lowest premium inside the trade — winners -0.161 vs losers -0.237; premium at the price peak — winners +0.000 vs losers -0.075; losers that reached ≥ +3 % net (give-backs) 5

P0 buckets (both blocks): ≤ −1.0 8 · 75% · +3.48 · −1.0…−0.5 2 · 0% · -4.10 · −0.5…−0.2 4 · 50% · +0.95 · −0.2…0 18 · 78% · +3.76 · > 0 13 · 62% · +2.12

## Part B — in-trade exit (primary: sell at the first 5m premium close ≤ −1.00 %)

| cell | master Δ | master w/o best 1 | batch Δ | batch w/o best 1 | fires (m / b) | stops saved / TPs cut | DCR %/day both today → rule | max DD | worst day |
|---|---|---|---|---|---|---|---|---|---|
| T0.50 | -0.29 | -0.76 | -0.81 | -0.97 | 3 / 6 | 2 / 7 | +3.04 → +2.27 | -16.9 → -11.7 | -6.0 → -6.7 |
| T0.75 | -0.14 | -0.60 | -0.81 | -0.97 | 2 / 6 | 2 / 6 | +3.04 → +2.32 | -16.9 → -11.7 | -6.0 → -6.7 |
| T1.00 ← primary | -0.14 | -0.60 | -0.79 | -0.97 | 2 / 6 | 2 / 6 | +3.04 → +2.34 | -16.9 → -11.6 | -6.0 → -6.7 |
| T1.50 | -0.14 | -0.60 | -0.94 | -0.97 | 2 / 5 | 1 / 6 | +3.04 → +2.20 | -16.9 → -16.9 | -6.0 → -6.7 |
| T0.50_up | +0.27 | -0.15 | -0.24 | -0.45 | 2 / 5 | 2 / 5 | +3.04 → +2.95 | -16.9 → -11.6 | -6.0 → -6.0 |
| T0.75_up | +0.41 | +0.00 | -0.24 | -0.45 | 1 / 5 | 2 / 4 | +3.04 → +3.00 | -16.9 → -11.6 | -6.0 → -6.0 |
| T1.00_up | +0.41 | +0.00 | -0.17 | -0.45 | 1 / 5 | 2 / 4 | +3.04 → +3.06 | -16.9 → -11.6 | -6.0 → -6.0 |
| T1.50_up | +0.41 | +0.00 | -0.44 | -0.45 | 1 / 4 | 1 / 4 | +3.04 → +2.82 | -16.9 → -16.9 | -6.0 → -6.0 |
| WID0.30 | -0.44 | -0.48 | -0.41 | -0.69 | 1 / 8 | 3 / 6 | +3.04 → +2.56 | -16.9 → -14.8 | -6.0 → -6.0 |
| WID0.30_up | +0.00 | +0.00 | +0.31 | +0.05 | 0 / 3 | 2 / 1 | +3.04 → +3.33 | -16.9 → -11.6 | -6.0 → -6.0 |

**Frozen bar (primary T1.00, Δ > 0 and w/o best 1 > 0 in master AND batch):** -0.14 · -0.60 · -0.79 · -0.97 → **NO CHANGE**

Primary fires: master BLURUSDT 10-30 min 4 today TP +6.00 → -1.22; master ONEUSDT 11-12 min 4 today STOP -4.10 → +1.24; batch EDENUSDT 12-21 min 49 today STOP -4.10 → +0.65; batch OUSDT 12-18 min 4 today TP +6.00 → -1.11; batch NOTUSDT 12-17 min 4 today TP +6.00 → +2.05; batch VANAUSDT 12-02 min 4 today TP +6.00 → -0.50; batch CYBERUSDT 11-20 min 4 today TP +6.00 → -1.59; batch IRYSUSDT 11-19 min 4 today TP +6.00 → +1.18

EDEN: P0 -0.922 · today -4.10 → T1.00 +0.65 (PREM, min 49.0) · T0.75 -0.04 · WID0.30 +4.41 (PREM, min 59.0)

