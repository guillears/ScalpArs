# EXH — Route B order flow at the signal (pre-registered: EXH_ROUTEB_FLOW_2026-12-17_PREREG.md)

```
cohort: real 69 · blocked priced 29 · no-spot priced (sensitivity) 0 · unpriced / path open 2
coverage: book ≥ 25 / 30 min on 97 / 98 rows
validation: |recorder mid T−1 − entry / decision price| median 0.250 % (gate < 0.5) · p90 1.129 %
pricing parity: blocked-side pricer on 67 real fills vs booked net — median |diff| 0.09 pts (gate < 0.3) · share within 0.5 pts 78% (booked includes funding; the pricer is ex-funding)

## MAIN cohort (real fills + priced blocked signals): 97 rows · real 69 · blocked 28
  F1a_liq_short_share: scored 97 / 97 (unscored never counted as rest)
  F1b_buy_share_accel: scored 97 / 97 (unscored never counted as rest)
  F2a_sell_share_15: scored 97 / 97 (unscored never counted as rest)
  F2b_ask_share_05: scored 97 / 97 (unscored never counted as rest)
  F3a_cost_buy_10k: scored 89 / 97 (unscored never counted as rest)
  F3b_ask_bid_1: scored 97 / 97 (unscored never counted as rest)
  F4a_oi_chg_30: scored 90 / 97 (unscored never counted as rest)
  F4b_top_pos_chg_30: scored 90 / 97 (unscored never counted as rest)
  family null (day-shuffle, 2000): 95th pct of the max loser-side t = 2.70
  | feature | split | loser side | N in / out | avg in | avg out | Δ | t (loser) | family p |
  |---|---|---|---|---|---|---|---|---|
  | F1b_buy_share_accel | tercile (-0.02016/0.01037) | hi | 33 / 33 | -0.20 | +1.28 | -1.48 | +0.93 | 0.773 |
  | F1a_liq_short_share | tercile (0.000112/0.0009187) | hi | 33 / 33 | -0.44 | +0.69 | -1.14 | +0.76 | 0.850 |
  | F3a_cost_buy_10k | tercile (12.77/16.23) | hi | 30 / 30 | +0.40 | +1.46 | -1.06 | +0.66 | 0.888 |
  | F1a_liq_short_share | median (0.0003043) | hi | 49 / 48 | +0.17 | +0.73 | -0.56 | +0.54 | 0.921 |
  | F4a_oi_chg_30 | tercile (-0.01905/3.747) | lo | 30 / 30 | +1.14 | +1.84 | -0.69 | +0.40 | 0.953 |
  | F1b_buy_share_accel | median (-0.003464) | hi | 49 / 48 | +0.45 | +0.44 | +0.01 | -0.01 | 0.997 |
  | F3a_cost_buy_10k | median (14.15) | hi | 45 / 44 | +0.51 | +0.32 | +0.19 | -0.14 | 0.999 |
  | F4a_oi_chg_30 | median (2.149) | lo | 45 / 45 | +0.72 | +0.43 | +0.29 | -0.25 | 0.999 |
  | F2a_sell_share_15 | tercile (0.5136/0.5329) | lo | 33 / 33 | +1.03 | +0.03 | +1.00 | -0.55 | 1.000 |
  | F2a_sell_share_15 | median (0.5221) | lo | 49 / 48 | +1.16 | -0.28 | +1.44 | -1.01 | 1.000 |
  | F2b_ask_share_05 | tercile (0.5042/0.5484) | lo | 33 / 33 | +2.38 | -0.47 | +2.85 | -1.57 | 1.000 |
  | F3b_ask_bid_1 | tercile (1.009/1.252) | lo | 33 / 33 | +1.96 | -0.80 | +2.76 | -1.85 | 1.000 |
  | F4b_top_pos_chg_30 | tercile (-0.03753/0.002167) | lo | 30 / 30 | +2.40 | -0.01 | +2.41 | -1.88 | 1.000 |
  | F3b_ask_bid_1 | median (1.119) | lo | 49 / 48 | +1.79 | -0.93 | +2.72 | -2.01 | 1.000 |
  | F2b_ask_share_05 | median (0.5307) | lo | 49 / 48 | +1.81 | -0.94 | +2.75 | -2.04 | 1.000 |
  | F4b_top_pos_chg_30 | median (-0.01085) | lo | 45 / 45 | +1.82 | -0.67 | +2.48 | -2.21 | 1.000 |

## Pass legs (only rows with t ≥ the family threshold)
  none reaches the family threshold

## REAL FILLS ONLY (information; leg 4): 69 rows · real 69 · blocked 0
  F1a_liq_short_share: scored 69 / 69 (unscored never counted as rest)
  F1b_buy_share_accel: scored 69 / 69 (unscored never counted as rest)
  F2a_sell_share_15: scored 69 / 69 (unscored never counted as rest)
  F2b_ask_share_05: scored 69 / 69 (unscored never counted as rest)
  F3a_cost_buy_10k: scored 63 / 69 (unscored never counted as rest)
  F3b_ask_bid_1: scored 69 / 69 (unscored never counted as rest)
  F4a_oi_chg_30: scored 63 / 69 (unscored never counted as rest)
  F4b_top_pos_chg_30: scored 63 / 69 (unscored never counted as rest)
  family null (day-shuffle, 2000): 95th pct of the max loser-side t = 2.25
  | feature | split | loser side | N in / out | avg in | avg out | Δ | t (loser) | family p |
  |---|---|---|---|---|---|---|---|---|
  | F1a_liq_short_share | median (0.0002856) | hi | 35 / 34 | -1.15 | +0.39 | -1.54 | +1.19 | 0.540 |
  | F3a_cost_buy_10k | tercile (12.64/16.1) | hi | 21 / 21 | -0.53 | +1.28 | -1.81 | +1.02 | 0.677 |
  | F1a_liq_short_share | tercile (0.0001014/0.0008513) | hi | 23 / 23 | -2.01 | -0.40 | -1.61 | +0.87 | 0.778 |
  | F1b_buy_share_accel | tercile (-0.01907/0.01106) | hi | 23 / 23 | -0.47 | +0.90 | -1.37 | +0.79 | 0.824 |
  | F2a_sell_share_15 | tercile (0.5148/0.5318) | lo | 23 / 23 | -0.97 | -0.83 | -0.14 | +0.08 | 0.997 |
  | F3a_cost_buy_10k | median (13.65) | hi | 32 / 31 | -0.49 | -0.53 | +0.04 | -0.03 | 1.000 |
  | F4a_oi_chg_30 | tercile (-0.01905/3.547) | lo | 21 / 21 | +0.46 | +0.35 | +0.11 | -0.05 | 1.000 |
  | F1b_buy_share_accel | median (-0.003764) | hi | 35 / 34 | -0.35 | -0.44 | +0.09 | -0.07 | 1.000 |
  | F2a_sell_share_15 | median (0.5221) | lo | 35 / 34 | -0.07 | -0.73 | +0.66 | -0.48 | 1.000 |
  | F4b_top_pos_chg_30 | median (-0.006) | lo | 32 / 31 | +0.04 | -0.80 | +0.83 | -0.67 | 1.000 |
  | F4b_top_pos_chg_30 | tercile (-0.0315/0.0068) | lo | 21 / 21 | +1.04 | +0.08 | +0.96 | -0.68 | 1.000 |
  | F4a_oi_chg_30 | median (2.06) | lo | 32 / 31 | +0.13 | -0.89 | +1.03 | -0.75 | 1.000 |
  | F2b_ask_share_05 | median (0.5351) | lo | 35 / 34 | +0.75 | -1.57 | +2.31 | -1.41 | 1.000 |
  | F2b_ask_share_05 | tercile (0.5134/0.5488) | lo | 23 / 23 | +1.96 | -0.72 | +2.68 | -1.42 | 1.000 |
  | F3b_ask_bid_1 | tercile (1.015/1.254) | lo | 23 / 23 | +1.33 | -1.51 | +2.83 | -1.63 | 1.000 |
  | F3b_ask_bid_1 | median (1.179) | lo | 35 / 34 | +0.93 | -1.76 | +2.69 | -1.80 | 1.000 |

Notes: depth features F2b / F3a / F3b read the 20-level book (`ask_usd_*` are lower bounds when 20 levels do not reach the band); liquidations are the forceOrder snapshot stream (a sample); real rows are anchored on the fill minute, blocked rows on the journal signal time.

VERDICT: NOTHING — no order-flow mechanism separates EXH losers
```
