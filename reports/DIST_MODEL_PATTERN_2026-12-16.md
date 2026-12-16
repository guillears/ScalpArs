# DIST — walk-forward model + chart-pattern features (2026-12-16)

Pre-registered: reports/DIST_MODEL_PATTERN_2026-12-16_PREREG.md. Backtest 1,493 today's-stack DIST fills, net = Exit B with live costs.

## Test ① — walk-forward model vs candle size

Features (114): g_RSI5, g_RSI15, g_RSI1H, g_RSI2_15, g_BBRE15, g_STOCH15, g_VSW15, g_MACD15, g_EMAX15, g_ST15, g_DON15, g_VWAPF, g_VWAPSTR, g_FB4, g_FB1, g_FBC4, g_FBC1, g_T1, g_DV15, g_DV1H, g_DT, g_P2K, g_P2R, g_WS2, g_WS4, g_TIME2, g_TIME4, g_TIME8, g_TIME12, g_TIME24, atr15_pct, vol24, lvol24, vd, vd24, q5, hrs_since_spike, hrs_since_peak, run_pct, dd_peak_pct, dist_vwap_pct, dist_base_pct, vmult15, rsi5, rsi15, adx15, di_diff15, gap15, bar_ret_pct, upwick_share, rsi1h, adx1h, di_diff1h, gap1h, atr1h_pct, rsi4h, ret1h_pct, ret4h_pct, ret24h_pct, list_age_d, fund_last, fund_hourly, prem_last, prem_chg1h, prem_vs24h, oi_chg1h, oi_chg4h, oi_to_vol24, oi_quad, taker_1h, top_pos_ls, top_acct_ls, glob_ls, top_pos_chg4h, spot_share1h, ssc, btc_ret1h, btc_ret4h, btc_ret1d, btc_regime, btc_adx5, btc_rsi5, btc_rsi1h, btc_slope1h_sign, btc_rsi4h, btc_d1_regime, breadth, breadth_n, frz_24h, frz_active72, vshare, vshare_rel, n_flagged, g_R_D2, g_R_D3, g_R_D5, g_R_K3, g_R_K5, g_R_D3N2, g_R_K5N2, g_ANY, n_prior_vsw_red, close_pos15, lowwick15, range15_pct, last5_share, oi_chg15m, oi_chg30m, top_pos_chg1h, top_acct_chg4h, top_pos_chg4h_rel, top_acct_chg4h_rel, pos_minus_acct_rel, glob_chg4h

| ranking (OOS 2025-Q1 → 2026-Q4) | N | Q1 avg | Q2 | Q3 | Q4 | Q5 avg | Q5 − Q1 | mean IC | Q5 − Q1 per half-year |
|---|---|---|---|---|---|---|---|---|---|
| candle size (benchmark) | 1115 | +0.53 | +0.43 | +0.70 | +0.87 | +1.99 | +1.45 | -0.044 | 2025-H1 -0.03 · 2025-H2 +0.72 · 2026-H1 +2.72 · 2026-H2 +2.46 |
| GBM | 1115 | +1.52 | +0.62 | +0.79 | +0.92 | +0.68 | -0.83 | -0.014 | 2025-H1 -2.04 · 2025-H2 -1.86 · 2026-H1 -0.48 · 2026-H2 +1.57 |
| GAM | 1115 | +1.63 | +0.79 | +0.23 | +0.86 | +1.02 | -0.61 | -0.017 | 2025-H1 -2.19 · 2025-H2 -0.42 · 2026-H1 -0.59 · 2026-H2 +0.19 |
| GBM + patterns | 1115 | +1.06 | +1.32 | +0.97 | +0.60 | +0.57 | -0.49 | -0.046 | 2025-H1 -3.59 · 2025-H2 -1.15 · 2026-H1 -0.88 · 2026-H2 +3.54 |

Shuffled-target null (100 refits each, target permuted inside every training set):

- **GBM:** Q5 − Q1 -0.83 vs null 95th pct +1.34 (p 0.90) → (a) ✗ · top quintile +0.68 vs candle top +1.99: Δ day-block CI -2.44 … -0.11, P(Δ > 0) 0.02 → (b) ✗ · half-years positive 1 / 4 → (c) ✗ → **FAIL**
- **GAM:** Q5 − Q1 -0.61 vs null 95th pct +1.10 (p 0.79) → (a) ✗ · top quintile +1.02 vs candle top +1.99: Δ day-block CI -2.26 … +0.31, P(Δ > 0) 0.07 → (b) ✗ · half-years positive 1 / 4 → (c) ✗ → **FAIL**

## Test ② — chart-pattern features of the top

| feature | coverage | DESIGN cuts | tested |
|---|---|---|---|
| P1 | 100 % | ≤ 0.298 · > 0.436 | yes |
| P2 | 10 % | — | no (coverage < 80 %) |
| P3 | 100 % | ≤ 0.201 · > 0.357 | yes |
| P4 | 100 % | ≤ 0 vs > 0 (ties) | yes |
| P5 | 98 % | ≤ 2.53 · > 5.57 | yes |
| P6 | 99 % | 1 vs 0 | yes |
| P7 | 100 % | 1 vs 0 | yes |
| P8 | 100 % | ≤ 0.125 · > 0.255 | yes |

| feature | bucket | HOLDOUT good (N · avg) | HOLDOUT bad (N · avg) | Δ HOLDOUT | Δ DESIGN | t |
|---|---|---|---|---|---|---|
| P1 | all | 299 · +0.74 | 371 · +0.73 | +0.01 | +0.56 | +0.01 |
| P1 | VERY BIG | 84 · -0.11 | 114 · +3.23 | -3.34 | -2.54 | -3.00 |
| P1 | BIG | 89 · +1.24 | 108 · +0.31 | +0.93 | +0.54 | +0.89 |
| P1 | SMALL | 126 · +0.95 | 149 · -0.87 | +1.82 | +1.10 | +2.22 |
| P3 | all | 374 · +1.66 | 306 · +0.20 | +1.46 | -0.61 | +2.60 |
| P3 | VERY BIG | 230 · +2.19 | 0 · +nan | +nan | -8.71 | +nan |
| P3 | BIG | 114 · +1.07 | 42 · +0.29 | +0.78 | -2.43 | +0.57 |
| P3 | SMALL | 30 · -0.13 | 264 · +0.18 | -0.31 | -0.82 | -0.27 |
| P4 | all | 866 · +0.91 | 74 · +1.20 | -0.29 | +0.01 | -0.32 |
| P4 | VERY BIG | 196 · +1.78 | 49 · +2.22 | -0.44 | -1.76 | -0.34 |
| P4 | BIG | 274 · +1.15 | 9 · -2.23 | +3.38 | +0.62 | +1.44 |
| P4 | SMALL | 396 · +0.31 | 16 · -0.00 | +0.31 | +1.23 | +0.19 |
| P5 | all | 200 · +0.90 | 524 · +1.03 | -0.13 | -0.29 | -0.22 |
| P5 | VERY BIG | 57 · +2.41 | 142 · +1.93 | +0.48 | +2.21 | +0.39 |
| P5 | BIG | 69 · -0.20 | 140 · +1.35 | -1.55 | -2.46 | -1.49 |
| P5 | SMALL | 74 · +0.76 | 242 · +0.31 | +0.45 | +0.49 | +0.50 |
| P6 | all | 141 · +1.30 | 791 · +0.85 | +0.46 | -0.50 | +0.68 |
| P6 | VERY BIG | 53 · +1.43 | 190 · +1.99 | -0.56 | -0.93 | -0.45 |
| P6 | BIG | 33 · +2.15 | 245 · +0.83 | +1.32 | -2.58 | +0.96 |
| P6 | SMALL | 55 · +0.68 | 356 · +0.24 | +0.43 | +0.49 | +0.44 |
| P7 | all | 731 · +0.92 | 209 · +0.95 | -0.03 | +0.09 | -0.05 |
| P7 | VERY BIG | 186 · +2.09 | 59 · +1.18 | +0.91 | +1.98 | +0.77 |
| P7 | BIG | 229 · +1.15 | 54 · +0.58 | +0.57 | -0.55 | +0.52 |
| P7 | SMALL | 316 · +0.07 | 96 · +1.02 | -0.95 | +0.13 | -1.19 |
| P8 | all | 355 · +1.57 | 308 · +0.38 | +1.18 | -0.94 | +2.10 |
| P8 | VERY BIG | 114 · +2.21 | 63 · +0.60 | +1.61 | -0.48 | +1.31 |
| P8 | BIG | 102 · +1.97 | 105 · +0.58 | +1.39 | +0.07 | +1.37 |
| P8 | SMALL | 139 · +0.75 | 140 · +0.14 | +0.61 | -1.50 | +0.74 |

Luck test (27 finite tests of 28; P2 dropped on coverage, P3 × VERY BIG has no bad side by construction — a −7.1 % candle always closes near the bottom of the 2 h range; one-sided): max observed t +2.60 vs shuffled 95th percentile +3.17 → nothing passes

Descriptive (not tested): P2 defined on 149 fills — on 90 % the 72 h peak is within the 2 bars before the signal (DIST fires right at the top). P2 present +1.68 vs absent +0.90.

Model add-on: GBM Q5 − Q1 -0.83 → with P1–P8 -0.49 · mean IC -0.014 → -0.046

Notes: the walk-forward's first quarter (2025-Q1) trained on 378 fills (the PREREG said ≈ 550); the candle benchmark is in-sample (DL 748 found it on this data) so test (b) is deliberately harsh; the Spearman IC is a poor yardstick here (bigger candles carry wider ATR stops) — read the quintiles. DCR days = close day.

