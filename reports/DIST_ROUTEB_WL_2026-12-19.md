# DIST winners vs losers — Route B order flow at the signal (pre-registered: DIST_ROUTEB_WL_2026-12-19_PREREG.md)

```
# DIST × Route B — kept fills 27 · after the recorder start 26 (W 10 / L 16) · 20 days
coverage: book + trades ≥ 25 of 30 min on 25 / 26; OI 23; top-trader 23
validation: recorder mid (T−1) vs entry price median |diff| 0.51 % (gate < 0.5)

## DIST real fills (booked): 26 rows · real 26 · blocked 0
  F1a_liq_short_share: scored 25 / 26 (unscored never counted as rest)
  F1b_buy_share_accel: scored 25 / 26 (unscored never counted as rest)
  F2a_sell_share_15: scored 25 / 26 (unscored never counted as rest)
  F2b_ask_share_05: scored 25 / 26 (unscored never counted as rest)
  F3a_cost_buy_10k: scored 24 / 26 (unscored never counted as rest)
  F3b_ask_bid_1: scored 25 / 26 (unscored never counted as rest)
  F4a_oi_chg_30: scored 23 / 26 (unscored never counted as rest)
  F4b_top_pos_chg_30: scored 23 / 26 (unscored never counted as rest)
  family null (day-shuffle, 2000): 95th pct of the max loser-side t = 3.12
  | feature | split | loser side | N in / out | avg in | avg out | Δ | t (loser) | family p |
  |---|---|---|---|---|---|---|---|---|
  | F4b_top_pos_chg_30 | tercile (-0.08177/-0.0008667) | lo | 8 / 8 | -6.08 | +0.60 | -6.67 | +3.12 | 0.075 |
  | F2b_ask_share_05 | median (0.5184) | lo | 13 / 12 | -0.79 | +0.82 | -1.61 | +0.51 | 1.000 |
  | F3b_ask_bid_1 | median (1.105) | lo | 13 / 12 | -0.66 | +0.68 | -1.34 | +0.44 | 1.000 |
  | F2b_ask_share_05 | tercile (0.5055/0.5293) | lo | 9 / 9 | -0.41 | +1.17 | -1.58 | +0.44 | 1.000 |
  | F4b_top_pos_chg_30 | median (-0.0323) | lo | 12 / 11 | -0.75 | +0.43 | -1.18 | +0.41 | 1.000 |
  | F3a_cost_buy_10k | tercile (15.56/18.66) | hi | 8 / 8 | +0.18 | +0.41 | -0.23 | +0.06 | 1.000 |
  | F3a_cost_buy_10k | median (17.07) | hi | 12 / 12 | -0.44 | -0.42 | -0.03 | +0.01 | 1.000 |
  | F3b_ask_bid_1 | tercile (1.017/1.143) | lo | 9 / 9 | -0.44 | -0.59 | +0.15 | -0.04 | 1.000 |
  | F2a_sell_share_15 | tercile (0.5076/0.5196) | lo | 9 / 9 | -0.56 | -1.84 | +1.28 | -0.38 | 1.000 |
  | F4a_oi_chg_30 | median (9.838) | lo | 12 / 11 | +1.22 | -1.71 | +2.93 | -0.86 | 1.000 |
  | F1b_buy_share_accel | median (-0.003085) | hi | 13 / 12 | +1.44 | -1.59 | +3.03 | -0.91 | 1.000 |
  | F2a_sell_share_15 | median (0.5127) | lo | 13 / 12 | +1.43 | -1.58 | +3.01 | -1.09 | 1.000 |
  | F1a_liq_short_share | median (0.002393) | hi | 13 / 12 | +1.42 | -1.57 | +3.00 | -1.15 | 1.000 |
  | F1b_buy_share_accel | tercile (-0.02217/0.008242) | hi | 9 / 9 | +3.01 | -1.85 | +4.86 | -1.28 | 1.000 |
  | F4a_oi_chg_30 | tercile (7.835/21.01) | lo | 8 / 8 | +0.71 | -4.09 | +4.81 | -1.42 | 1.000 |
  | F1a_liq_short_share | tercile (0.001599/0.003013) | hi | 9 / 9 | +2.94 | -5.37 | +8.31 | -3.24 | 1.000 |

passes the family bar: 1
  F4b_top_pos_chg_30 tercile: legs {'halves': False, 'days': False, 'real': np.True_, 'fast': True}
```
