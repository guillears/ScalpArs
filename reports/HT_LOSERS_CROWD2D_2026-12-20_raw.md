COHORT today's stack + exit: 44 · 68% · +2.85 · 25 d · losers 14 · new since 12-10: 14 · 57% · +1.78 · 10 d

LOSER SHAPES (peak before the stop)
              N  peak  minutes
shape                         
GAVE_BACK_3+  4   4.3     23.3
MID_1_3       6   2.2     24.5
NEVER_WORKED  4   0.0      4.1

CROWDING (frozen DL 580 cut)
  all          crowded 26 · 73% · +3.36 · 18 d | not 18 · 61% · +2.11 · 13 d | unscored 0
  ≤ 12-10      crowded 18 · 67% · +2.72 · 13 d | not 12 · 83% · +4.29 · 8 d | unscored 0
  after 12-10  crowded 8 · 88% · +4.80 · 6 d | not 6 · 17% · -2.25 · 5 d | unscored 0
  Δ crowded − not +1.25 · day-bootstrap 90 % -1.53 … +4.87 · P(Δ ≤ 0) 0.24

NEAR_SPIKE_HIGH (fill within 1.4 % of the spike high)
  zone 5 · 40% · -0.11 · 5 d | rest 39 · 72% · +3.23 · 24 d | unscored 0
  decision dip depth (stamp, else the 12-10 rebuild):
                 N    WR   avg  days
dip_any                             
(0.0, 1.4]     8.0  0.50  0.92   7.0
(1.4, 2.0]     6.0  0.83  4.34   5.0
(2.0, 2.5]    12.0  0.58  1.93  10.0
(2.5, 3.0]     2.0  1.00  6.00   2.0
(3.0, 4.0]     6.0  0.50  1.15   6.0
(4.0, 100.0]   9.0  0.89  4.88   8.0

ALL-VARIABLE W/L SCREEN (entry_* + the two ratios)

losers vs winners: N 44 (target 14) · 86 variables · best |AUC−0.5| 0.210 · family-wise p 0.62
  range_position                     AUC 0.71 · target median 87.45 vs 78.15
  rsi                                AUC 0.68 · target median 74.51 vs 66.22
  adx_delta                          AUC 0.67 · target median 1.439 vs 0.5022
  vol_mcap_ratio                     AUC 0.33 · target median 1.572 vs 1.865
  pos_di                             AUC 0.66 · target median 36.42 vs 30.04
  adx                                AUC 0.65 · target median 41.69 vs 33.11

never-worked vs rest: N 44 (target 4) · 86 variables · best |AUC−0.5| 0.366 · family-wise p 0.48
  frenzy_willy_wait_bars             AUC 0.87 · target median 5.5 vs 2
  rsi                                AUC 0.81 · target median 80.72 vs 68.17
  btc_1h_slope                       AUC 0.80 · target median 0.0236 vs -0.178
  btc_off24h_pct                     AUC 0.80 · target median -0.83 vs -2.385
  rsi_prev                           AUC 0.79 · target median 88.91 vs 73.5
  pos_di                             AUC 0.79 · target median 43.62 vs 32.32

gave-back / mid losers vs rest: N 44 (target 10) · 86 variables · best |AUC−0.5| 0.169 · family-wise p 0.99
  bracket_max_leverage               AUC 0.33 · target median 10 vs 20
  vol_mcap_ratio                     AUC 0.33 · target median 1.535 vs 1.842
  frenzy_vs_vwap_pct                 AUC 0.34 · target median 0.4705 vs 1.317
  frenzy_run_pct                     AUC 0.34 · target median 10.88 vs 16.37
  btc_eff72                          AUC 0.34 · target median 0.0155 vs 0.033
  frenzy_hours                       AUC 0.34 · target median 0.25 vs 0.33

PRE-REGISTERED CROWDING × SECOND VARIABLE (reports/HT_CROWD2D_2026-12-20_PREREG.md)

T3 BTC 4h EMA50−200 gap: range -16.85 … -1.24 — never > 0 on these fills → cannot be tested

T1 BTC off 30d high (> median -27.1 = HIGH)
  HIGH ≤12-10 crowded 15 ·  73% · +3.41 · 10 d   not  6 ·  67% · +2.59 · 6 d   Δ +0.81
  HIGH after  crowded  0 ·   0% · +0.00 · 0 d   not  1 ·   0% · -4.06 · 1 d   Δ +nan
  HIGH all    crowded 15 ·  73% · +3.41 · 10 d   not  7 ·  57% · +1.64 · 7 d   Δ +1.76
  LOW  ≤12-10 crowded  3 ·  33% · -0.71 · 3 d   not  6 · 100% · +6.00 · 3 d   Δ -6.71
  LOW  after  crowded  8 ·  88% · +4.80 · 6 d   not  5 ·  20% · -1.89 · 4 d   Δ +6.68
  LOW  all    crowded 11 ·  73% · +3.30 · 8 d   not 11 ·  64% · +2.41 · 7 d   Δ +0.88

T2 BTC 24h return (> 0 = HIGH)
  HIGH ≤12-10 crowded  9 ·  67% · +2.65 · 7 d   not  5 ·  60% · +1.91 · 5 d   Δ +0.74
  HIGH after  crowded  4 · 100% · +6.00 · 3 d   not  3 ·   0% · -3.70 · 3 d   Δ +9.70
  HIGH all    crowded 13 ·  77% · +3.68 · 9 d   not  8 ·  38% · -0.19 · 8 d   Δ +3.87
  LOW  ≤12-10 crowded  9 ·  67% · +2.79 · 6 d   not  7 · 100% · +6.00 · 3 d   Δ -3.21
  LOW  after  crowded  4 ·  75% · +3.60 · 3 d   not  3 ·  33% · -0.79 · 2 d   Δ +4.39
  LOW  all    crowded 13 ·  69% · +3.04 · 9 d   not 10 ·  80% · +3.96 · 5 d   Δ -0.92

T4 dip depth (> median 2.29 = HIGH)
  HIGH ≤12-10 crowded  8 ·  62% · +2.40 · 7 d   not  5 · 100% · +6.00 · 4 d   Δ -3.60
  HIGH after  crowded  6 · 100% · +6.01 · 6 d   not  3 ·   0% · -3.71 · 3 d   Δ +9.72
  HIGH all    crowded 14 ·  79% · +3.94 · 13 d   not  8 ·  62% · +2.36 · 7 d   Δ +1.59
  LOW  ≤12-10 crowded 10 ·  70% · +2.98 · 9 d   not  7 ·  71% · +3.08 · 5 d   Δ -0.10
  LOW  after  crowded  2 ·  50% · +1.18 · 2 d   not  3 ·  33% · -0.78 · 3 d   Δ +1.96
  LOW  all    crowded 12 ·  67% · +2.68 · 11 d   not 10 ·  60% · +1.92 · 8 d   Δ +0.76

T5 run % (> median 13.7 = HIGH)
  HIGH ≤12-10 crowded  9 ·  67% · +2.80 · 7 d   not  6 · 100% · +5.99 · 3 d   Δ -3.19
  HIGH after  crowded  3 · 100% · +6.00 · 3 d   not  4 ·  25% · -1.27 · 4 d   Δ +7.28
  HIGH all    crowded 12 ·  75% · +3.60 · 10 d   not 10 ·  70% · +3.09 · 7 d   Δ +0.51
  LOW  ≤12-10 crowded  9 ·  67% · +2.64 · 8 d   not  6 ·  67% · +2.59 · 5 d   Δ +0.04
  LOW  after  crowded  5 ·  80% · +4.08 · 4 d   not  2 ·   0% · -4.19 · 2 d   Δ +8.27
  LOW  all    crowded 14 ·  71% · +3.15 · 12 d   not  8 ·  50% · +0.90 · 7 d   Δ +2.25
T1 BTC off 30d high: interaction +0.88 · family-wise p 0.997
T2 BTC 24h return: interaction +4.80 · family-wise p 0.326
T4 dip depth: interaction +0.83 · family-wise p 0.998
T5 run %: interaction -1.74 · family-wise p 0.954

EXPLORATORY crowding × 75 stamps: best |interaction| 6.35 · family-wise p 0.780
  btc_off24lo_pct                  +6.35
  desired_notional                 +6.22
  btc_price                        -5.49
  rsi                              +5.42
  btc_rsi_1h_prev                  +5.29
  alt_corr24                       -5.04
