# FLATBASE_SHORT redesign — verdict (2026-12-12)

**NO CHANGE.** Nothing passed the pre-registered bars: 0 of 6 regime switches, 0 of 47 entry tests (27 new variables + 20 prior-null context tests) and 0 of 112 exit cells. Research only: no bot, config, filter, exit or size change.

- **Regime switch:** bull and bear BTC both earn the same (+1.05 vs +0.99 per fill, p 0.92). Every switch lowers the daily compound return over the full backtest, and half-years mostly get worse. The batch days were all BTC-bear / ≤ −20 %. A switch would have skipped them, but the same bear state earned +1.07 per fill across 2026 (holdout). Blocking it now would be fitting the rule to this one batch.
- **The batch reads badly in the backtest too:** batch days are 21 · 62 % · −1.25 in the backtest vs −0.69 live. That points to the market period, not to execution.
- **New entry variables (OI, long/short ratios):** best |Δ| 1.37 vs a shuffled null of 1.90. 0 pass.
- **ATR-scaled exits:** the best cell (15m ATR, TP 4× / stop 8×, no cap) adds +0.70 per fill, but its CI crosses 0 (family p 0.26). It turns negative without its best 5 % of fills, max DD goes −15.9 → −28.4 %, the worst day −5.6 → −18.3 %, and the real batch is worse (−0.69 → −0.76). Every capped 15m ATR cell is worse than today; the capped 1h ATR cells are at about 0 (best +0.004 per fill).
- **Fixed grid (context; DL 603 / 679):** TP 6 / stop 12 and TP 8 / stop 12 at 72 h improve the backtest by +0.30 / +0.42 per fill, but the CIs touch 0 and the gains turn negative without the best 5 % of fills. The batch days get worse (−1.28 / −1.12).
- **Kelly at the Wilson floor, today's exit:** +0.119 over the full backtest (−0.008 DESIGN, +0.142 HOLDOUT), −0.74 on the batch.

Report-stage fixes made 12-12 before these numbers were read (the agent's run died on the first one): (1) the last day of the study was computed from a nanosecond timestamp as if it were milliseconds; (2) the real-fills frame was built before its `net` column existed.

**Pre-registered validation gate FAILED on real fills (disclosed):** the PREREG requires the replica to match the reference within 0.02 on ≥ 98 % of rows. The backtest passes exactly (100 %, max 0.000), and the backtest decides. Master passes on only 70 % (6 of 20 rows off by > 0.02, max 15.16), batch on 95 %. The worst is LIGHTUSDT (re-admitted): it replicates as a stop (−10.22) where the real fill won (+4.94), so the master replica reads 90 % · +3.42 instead of 95 % · +4.20. **Read the master / batch columns as approximate.**

Review notes (deep review 12-12, no number or verdict changes): the entry pass check uses 2 legs (family p < 0.05 + loser side), looser than the PREREG's predicted side + DESIGN / HOLDOUT sign + expectancy legs, so 0 / 47 is robust · the switch pass has no combined flag; every switch already fails bar ② · PREREG line 34 says 'OFF cohort' where the code (correctly) judges the ON / blocked cohort (frozen typo) · the uniform-degradation splits use an ATR median instead of the pre-registered tercile and leave out the hold split.

---

# FLATBASE_SHORT redesign — regime switch · new entry variables · ATR-scaled exits (2026-12-12)

Research only. No bot, config, filter, exit or size change. Pre-registration: `reports/FLATBASE_REDESIGN_2026-12-12_PREREG.md` (written before any outcome). Script: `scripts/FLATBASE_REDESIGN_2026-12-12.py`. Data: `reports/FLATBASE_REDESIGN_2026-12-12_data/`.

## 0 · Validation (before any number is quoted)

- backtest: 610 fills priced · replica at TP 5 / stop 10 / 72 h vs the reference net: |Δ| ≤ 0.02 on 100.0% · ≤ 0.10 on 100.0% · max 0.000 · same exit reason 100.0%
- master: 20 fills priced · replica at TP 5 / stop 10 / 72 h vs the reference net: |Δ| ≤ 0.02 on 70.0% · ≤ 0.10 on 90.0% · max 15.155
- batch: 20 fills priced · replica at TP 5 / stop 10 / 72 h vs the reference net: |Δ| ≤ 0.02 on 95.0% · ≤ 0.10 on 100.0% · max 0.037
  real rows off by > 0.10: LIGHTUSDT HH re-admitted (real fill) ref +4.94 replica -10.22, BARDUSDT HH re-admitted (real fill) ref -10.09 replica -10.22
- cohorts: backtest 610 (expected 610) · master 20 · batch 20 (B29: master 20 · 95 % · +4.20 / batch 20 · 65 % · −0.69) → replica master 20 · 90 % · +3.42 · batch 20 · 65 % · -0.69 · backtest 610 · 74 % · +1.02
- reference nets: master 20 · 95 % · +4.20 · batch 20 · 65 % · -0.69 · backtest 610 · 74 % · +1.02
- futures 5m only (parity chain sources). ATR15 coverage 100% bt / 100% real · metrics coverage (oi_value) 100% bt / 95% real · breadth 100% bt / 100% real
- cross-check vs the B29_FB_3D stamped features on 527 common fills: breadth corr 0.913 · global L/S corr 1.000 · OI 4 h corr 1.000 · 1 h ATR corr 1.000

Today's exit, one size X = 0.24375 (0.2 × 5×): backtest ALL 610 · 74 % · +1.02; breakeven / Wilson floor / Kelly at floor below.

## ① Regime as an on/off switch (sleeve-kill ②: sign first, then buckets; DAY and EPISODE units)

Backtest today's exit: breakeven WR 67.2 % · Wilson floor 71.1 % · Kelly at floor +0.119 · at observed +0.211

| switch (ON = no entry) | ON N · WR · avg | OFF N · WR · avg | ON days | episodes | ON 95 % ep-CI | ON 95 % day-CI | largest ep. loss share | ON DESIGN | ON HOLDOUT | ON pre-batch | bar ① WR<BE | bar ② hi<0 | bar ③ ≥8 ep ∧ <50 % | bar ④ N≥15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 BTC 1d bear (EMA50 < EMA200) | 337 · 74 % · +0.99 | 273 · 74 % · +1.05 | 186 | 12 | +0.02 … +1.91 | +0.23 … +1.72 | 50 % | 46 · 72 % · +0.47 | 291 · 75 % · +1.07 | 316 · 75 % · +1.14 | ✗ | ✗ | ✗ | ✓ |
| S2 BTC ≤ −10 % off 30 d high | 174 · 72 % · +0.71 | 436 · 75 % · +1.14 | 107 | 26 | +0.16 … +1.45 | -0.31 … +1.64 | 22 % | 66 · 71 % · +0.76 | 108 · 73 % · +0.68 | 153 · 74 % · +0.98 | ✗ | ✗ | ✓ | ✓ |
| S3 BTC ≤ −20 % off 30 d high | 74 · 74 % · +0.86 | 536 · 74 % · +1.04 | 42 | 12 | -0.41 … +2.84 | -0.75 … +2.45 | 81 % | 15 · 80 % · +1.90 | 59 · 73 % · +0.59 | 53 · 79 % · +1.69 | ✗ | ✗ | ✗ | ✓ |
| S4 breadth < 50 % | 349 · 73 % · +0.82 | 261 · 75 % · +1.28 | 238 | 60 | +0.06 … +1.53 | +0.11 … +1.52 | 14 % | 143 · 69 % · +0.31 | 206 · 76 % · +1.18 | 335 · 73 % · +0.89 | ✗ | ✗ | ✓ | ✓ |
| S5 breadth ≥ 70 % | 104 · 71 % · +0.74 | 506 · 75 % · +1.07 | 83 | 50 | -0.44 … +1.89 | -0.51 … +1.95 | 14 % | 65 · 72 % · +1.02 | 39 · 69 % · +0.27 | 100 · 73 % · +1.06 | ✗ | ✗ | ✓ | ✓ |
| S6 bear ∧ breadth < 50 % | 195 · 73 % · +0.70 | 415 · 75 % · +1.17 | 125 | 18 | -0.34 … +1.63 | -0.28 … +1.66 | 34 % | 27 · 67 % · -0.38 | 168 · 74 % · +0.87 | 181 · 73 % · +0.81 | ✗ | ✗ | ✓ | ✓ |

Buckets (backtest, today's exit; day counts in brackets):

| var | bucket | all | DESIGN | HOLDOUT | pre-batch | batch days |
|---|---|---|---|---|---|---|
| BTC dd30 | ≤ −20 | 74 · 74 % · +0.86 (42 d) | 15 · 80 % · +1.90 | 59 · 73 % · +0.59 | 53 · 79 % · +1.69 | 21 · 62 % · -1.25 |
| BTC dd30 | −20 … −10 | 100 · 71 % · +0.60 (65 d) | 51 · 69 % · +0.43 | 49 · 73 % · +0.78 | 100 · 71 % · +0.60 | 0 |
| BTC dd30 | > −10 | 436 · 75 % · +1.14 (267 d) | 185 · 71 % · +0.65 | 251 · 77 % · +1.50 | 436 · 75 % · +1.14 | 0 |
| breadth | < 30 | 221 · 71 % · +0.58 (160 d) | 107 · 72 % · +0.75 | 114 · 71 % · +0.41 | 210 · 72 % · +0.73 | 11 · 55 % · -2.40 |
| breadth | 30–50 | 128 · 76 % · +1.25 (100 d) | 36 · 61 % · -0.99 | 92 · 82 % · +2.12 | 125 · 75 % · +1.16 | 3 · 100 % · +4.95 |
| breadth | 50–70 | 157 · 78 % · +1.63 (104 d) | 43 · 77 % · +1.37 | 114 · 79 % · +1.73 | 154 · 78 % · +1.57 | 3 · 100 % · +4.93 |
| breadth | ≥ 70 | 104 · 71 % · +0.74 (83 d) | 65 · 72 % · +1.02 | 39 · 69 % · +0.27 | 100 · 73 % · +1.06 | 4 · 25 % · -7.36 |
| BTC 1d EMA50 vs 200 | bull | 273 · 74 % · +1.05 (188 d) | 205 · 71 % · +0.72 | 68 · 81 % · +2.04 | 273 · 74 % · +1.05 | 0 |
| BTC 1d EMA50 vs 200 | bear | 337 · 74 % · +0.99 (186 d) | 46 · 72 % · +0.47 | 291 · 75 % · +1.07 | 316 · 75 % · +1.14 | 21 · 62 % · -1.25 |

Bull − bear avg difference (day bootstrap): +0.06 %/fill, 95 % -0.97 … +1.10, two-sided p 0.92

Switch before → after, one size (backtest; P&L on the exit day). 'after' drops the ON fills.

| switch | block | before N·avg | before DCR · DD · worst | after N·avg | after DCR · DD · worst |
|---|---|---|---|---|---|
| S1 | ALL | 610 · +1.02 | +0.158 · -15.9 · -5.6 | 273 · +1.05 | +0.073 · -10.9 · -5.2 |
| S1 | DESIGN < 2026 | 251 · +0.68 | +0.068 · -13.1 · -5.2 | 205 · +0.72 | +0.060 · -8.9 · -5.2 |
| S1 | HOLDOUT 2026 | 359 · +1.25 | +0.303 · -14.0 · -5.6 | 68 · +2.04 | +0.095 · -10.9 · -3.8 |
| S1 | PRE-BATCH < 11-18 | 589 · +1.10 | +0.170 · -15.9 · -5.3 | 273 · +1.05 | +0.075 · -10.9 · -5.2 |
| S1 | BATCH DAYS 11-18 → 12-11 | 21 · -1.25 | -0.287 · -12.0 · -5.6 | 0 | +0.000 · 0 · 0 |
| S2 | ALL | 610 · +1.02 | +0.158 · -15.9 · -5.6 | 436 · +1.14 | +0.128 · -15.1 · -5.3 |
| S2 | DESIGN < 2026 | 251 · +0.68 | +0.068 · -13.1 · -5.2 | 185 · +0.65 | +0.048 · -8.3 · -2.9 |
| S2 | HOLDOUT 2026 | 359 · +1.25 | +0.303 · -14.0 · -5.6 | 251 · +1.50 | +0.256 · -15.1 · -5.3 |
| S2 | PRE-BATCH < 11-18 | 589 · +1.10 | +0.170 · -15.9 · -5.3 | 436 · +1.14 | +0.131 · -15.1 · -5.3 |
| S2 | BATCH DAYS 11-18 → 12-11 | 21 · -1.25 | -0.287 · -12.0 · -5.6 | 0 | +0.000 · 0 · 0 |
| S3 | ALL | 610 · +1.02 | +0.158 · -15.9 · -5.6 | 536 · +1.04 | +0.142 · -16.0 · -5.3 |
| S3 | DESIGN < 2026 | 251 · +0.68 | +0.068 · -13.1 · -5.2 | 236 · +0.60 | +0.056 · -13.1 · -5.2 |
| S3 | HOLDOUT 2026 | 359 · +1.25 | +0.303 · -14.0 · -5.6 | 300 · +1.38 | +0.281 · -14.1 · -5.3 |
| S3 | PRE-BATCH < 11-18 | 589 · +1.10 | +0.170 · -15.9 · -5.3 | 536 · +1.04 | +0.146 · -16.0 · -5.3 |
| S3 | BATCH DAYS 11-18 → 12-11 | 21 · -1.25 | -0.287 · -12.0 · -5.6 | 0 | +0.000 · 0 · 0 |
| S4 | ALL | 610 · +1.02 | +0.158 · -15.9 · -5.6 | 261 · +1.28 | +0.086 · -6.2 · -5.6 |
| S4 | DESIGN < 2026 | 251 · +0.68 | +0.068 · -13.1 · -5.2 | 108 · +1.16 | +0.052 · -6.2 · -3.9 |
| S4 | HOLDOUT 2026 | 359 · +1.25 | +0.303 · -14.0 · -5.6 | 153 · +1.36 | +0.141 · -6.2 · -5.6 |
| S4 | PRE-BATCH < 11-18 | 589 · +1.10 | +0.170 · -15.9 · -5.3 | 254 · +1.37 | +0.093 · -6.2 · -5.1 |
| S4 | BATCH DAYS 11-18 → 12-11 | 21 · -1.25 | -0.287 · -12.0 · -5.6 | 7 · -2.09 | -0.159 · -6.0 · -5.6 |
| S5 | ALL | 610 · +1.02 | +0.158 · -15.9 · -5.6 | 506 · +1.07 | +0.138 · -15.4 · -5.3 |
| S5 | DESIGN < 2026 | 251 · +0.68 | +0.068 · -13.1 · -5.2 | 186 · +0.56 | +0.040 · -13.1 · -5.2 |
| S5 | HOLDOUT 2026 | 359 · +1.25 | +0.303 · -14.0 · -5.6 | 320 · +1.37 | +0.297 · -13.8 · -5.3 |
| S5 | PRE-BATCH < 11-18 | 589 · +1.10 | +0.170 · -15.9 · -5.3 | 489 · +1.10 | +0.142 · -15.4 · -5.3 |
| S5 | BATCH DAYS 11-18 → 12-11 | 21 · -1.25 | -0.287 · -12.0 · -5.6 | 17 · +0.19 | +0.021 · -5.8 · -3.0 |
| S6 | ALL | 610 · +1.02 | +0.158 · -15.9 · -5.6 | 415 · +1.17 | +0.125 · -10.9 · -5.6 |
| S6 | DESIGN < 2026 | 251 · +0.68 | +0.068 · -13.1 · -5.2 | 224 · +0.80 | +0.074 · -8.9 · -5.2 |
| S6 | HOLDOUT 2026 | 359 · +1.25 | +0.303 · -14.0 · -5.6 | 191 · +1.59 | +0.207 · -10.9 · -5.6 |
| S6 | PRE-BATCH < 11-18 | 589 · +1.10 | +0.170 · -15.9 · -5.3 | 408 · +1.22 | +0.132 · -10.9 · -5.2 |
| S6 | BATCH DAYS 11-18 → 12-11 | 21 · -1.25 | -0.287 · -12.0 · -5.6 | 7 · -2.09 | -0.159 · -6.0 · -5.6 |

Half-years where the switch blocks ≥ 1 fill and its DCR is better: S1 0 / 3 · S2 0 / 6 · S3 1 / 5 · S4 1 / 6 · S5 2 / 5 · S6 1 / 3

Real fills by state (master traded only bull / shallow — it cannot judge the bear cells):

| set | bull | bear | dd30 ≤ −10 | dd30 ≤ −20 | breadth < 50 | breadth ≥ 50 |
|---|---|---|---|---|---|---|
| master | 20 · 90 % · +3.42 | 0 | 11 · 91 % · +3.55 | 2 · 100 % · +4.93 | 15 · 87 % · +2.91 | 5 · 100 % · +4.93 |
| batch | 0 | 20 · 65 % · -0.69 | 18 · 61 % · -1.32 | 18 · 61 % · -1.32 | 12 · 67 % · -0.35 | 8 · 62 % · -1.21 |

## Sleeve-kill ③ — uniform-degradation test (backtest batch days vs pre-batch, by cohort split)

| split | pre-batch | batch days | Δ avg |
|---|---|---|---|
| dist_base ≤ median (+11.3) | 295 · 70 % · +0.50 | 15 · 67 % · -0.45 | -0.96 |
| dist_base > median (+11.3) | 294 · 79 % · +1.70 | 6 · 50 % · -3.23 | -4.93 |
| funding ≤ median (-0.0454) | 295 · 75 % · +1.06 | 14 · 50 % · -3.26 | -4.32 |
| funding > median (-0.0454) | 294 · 74 % · +1.13 | 7 · 86 % · +2.78 | +1.65 |
| turnover ≤ median (+2.31) | 211 · 75 % · +1.21 | 4 · 75 % · +1.14 | -0.07 |
| turnover > median (+2.31) | 210 · 75 % · +1.00 | 14 · 57 % · -2.16 | -3.16 |
| 15m ATR ≤ median (+2.29) | 295 · 74 % · +1.09 | 9 · 56 % · -2.18 | -3.27 |
| 15m ATR > median (+2.29) | 294 · 75 % · +1.10 | 12 · 67 % · -0.55 | -1.65 |

## ② Entry variables never tested on Flatbase (+ prior-null context), backtest, today's exit

Coverage (backtest): oi_to_vol 100% · glob_ls_d1h 100% · glob_ls_d4h 100% · top_pos_ls_d1h 100% · top_pos_ls_d4h 100% · top_acct_ls_d1h 99% · top_acct_ls_d4h 99% · oi_chg_4h 100% · oi_chg_24h 84% · top_pos_ls 100% · top_acct_ls 99% · glob_ls 100% · taker_ls 100%

47 tests · shuffled-label null 95 % of max |Δ| = 1.90 · best |Δ| = 1.37

| var | test | cohort | Δ vs rest | family p | DESIGN | HOLDOUT | real 40 cohort |
|---|---|---|---|---|---|---|---|
| oi_chg_24h (ctx) | low tercile ≤ +39.9 | 172 · 81 % · +2.09 | +1.37 | +0.45 | 80 · 79 % · +1.79 | 92 · 84 % · +2.35 | 14 · 79 % · +1.51 |
| oi_chg_24h (ctx) | ≤ median +75.2 | 258 · 79 % · +1.75 | +1.15 | +0.75 | 112 · 75 % · +1.30 | 146 · 82 % · +2.09 | 20 · 75 % · +1.02 |
| top_acct_ls_d1h (NEW) | low tercile ≤ -0.00949 | 202 · 70 % · +0.32 | -1.01 | +0.90 | 81 · 64 % · -0.39 | 121 · 74 % · +0.79 | 14 · 86 % · +2.60 |
| top_pos_ls_d1h (NEW) | ≤ median +0.00354 | 304 · 78 % · +1.46 | +0.92 | +0.96 | 119 · 74 % · +0.91 | 185 · 80 % · +1.81 | 20 · 70 % · +0.24 |
| glob_ls_d1h (NEW) | sign ≤ 0 | 252 · 70 % · +0.49 | -0.87 | +0.97 | 100 · 66 % · +0.06 | 152 · 73 % · +0.77 | 19 · 84 % · +2.40 |
| top_pos_ls_d1h (NEW) | sign ≤ 0 | 266 · 78 % · +1.47 | +0.84 | +0.98 | 103 · 74 % · +0.85 | 163 · 80 % · +1.87 | 16 · 69 % · +0.01 |
| glob_ls_d1h (NEW) | low tercile ≤ -0.0103 | 203 · 71 % · +0.49 | -0.76 | +1.00 | 74 · 65 % · -0.25 | 129 · 74 % · +0.91 | 19 · 84 % · +2.40 |
| glob_ls_d4h (NEW) | high tercile > +0.0929 | 202 · 71 % · +0.52 | -0.72 | +1.00 | 104 · 72 % · +0.62 | 98 · 70 % · +0.41 | 6 · 83 % · +2.42 |
| oi_chg_24h (ctx) | sign ≤ 0 | 88 · 78 % · +1.73 | +0.67 | +1.00 | 48 · 77 % · +1.58 | 40 · 80 % · +1.91 | 7 · 71 % · +0.28 |
| top_acct_ls_d1h (NEW) | sign ≤ 0 | 240 · 71 % · +0.62 | -0.61 | +1.00 | 98 · 64 % · -0.29 | 142 · 76 % · +1.25 | 16 · 88 % · +2.89 |
| oi_chg_4h (ctx) | low tercile ≤ -10.6 | 203 · 73 % · +0.81 | -0.30 | +1.00 | 75 · 69 % · +0.32 | 128 · 76 % · +1.09 | 15 · 87 % · +2.73 |
| oi_chg_4h (ctx) | high tercile > -4.57 | 203 · 76 % · +1.35 | +0.51 | +1.00 | 80 · 74 % · +1.00 | 123 · 78 % · +1.57 | 12 · 58 % · -1.50 |
| oi_chg_24h (ctx) | high tercile > +126 | 172 · 75 % · +1.18 | +0.01 | +1.00 | 59 · 73 % · +1.01 | 113 · 76 % · +1.27 | 14 · 71 % · +0.32 |
| top_pos_ls (ctx) | ≤ median +1.24 | 304 · 73 % · +0.83 | -0.33 | +1.00 | 130 · 68 % · +0.19 | 174 · 76 % · +1.31 | 21 · 76 % · +1.09 |
| oi_to_vol (NEW) | ≤ median +0.0432 | 304 · 76 % · +1.24 | +0.48 | +1.00 | 123 · 76 % · +1.33 | 181 · 76 % · +1.18 | 23 · 74 % · +0.71 |
| top_pos_ls (ctx) | high tercile > +1.4 | 202 · 74 % · +1.06 | +0.10 | +1.00 | 82 · 71 % · +0.78 | 120 · 76 % · +1.26 | 9 · 67 % · -0.11 |

Entry tests with family p < 0.05 on the loser side: 0 → none passes; the exit grid below is judged on today’s full kept set

## ③ Exit redesign — ATR-scaled cells (the test) + fixed grid (context), backtest, paired Δ vs today

15m ATR(14) % at entry (backtest): median 2.29 · p10 1.24 · p90 4.21 · 1 h ATR median 4.80. Today's +5 / +10 = 2.2 / 4.4 median 15m ATRs.

Family: 112 cells · best paired Δ +0.705 %/fill (atr15·4/8·NOCAP) · max-statistic day-block sign-flip null 95 % = +1.267 → family p 0.261

**ATR cells, top 12 by Δ/fill** (today = 610 · 74 % · +1.02):

| cell | N · WR · avg | Δ/fill [95 % day CI] | Δ DESIGN / HOLDOUT | half-yrs + | Δ w/o best 5 % | Δ batch days | DCR before → after | max DD before → after | stopped: saved (Σ) · deeper Σ | new stops (Σ) | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| atr15·4/8·NOCAP | 610 · 72 % · +1.72 | +0.70 [-0.20 … +1.60] | +1.03 / +0.48 | 3 / 6 | -0.48 | +0.94 | +0.158 → +0.248 | -15.9 → -28.4 | 71 (+1004) · -590 | 31 (-924) | ✗ |
| atr1h·4/4·NOCAP | 610 · 65 % · +1.55 | +0.54 [-0.49 … +1.60] | +0.64 / +0.46 | 3 / 6 | -0.78 | +1.89 | +0.158 → +0.213 | -15.9 → -37.2 | 73 (+982) · -665 | 44 (-1268) | ✗ |
| atr15·8/8·NOCAP | 610 · 65 % · +1.53 | +0.51 [-0.56 … +1.54] | +0.94 / +0.21 | 3 / 6 | -0.80 | +0.73 | +0.158 → +0.207 | -15.9 → -36.4 | 70 (+985) · -595 | 53 (-1366) | ✗ |
| atr15·6/8·NOCAP | 610 · 67 % · +1.52 | +0.50 [-0.55 … +1.54] | +0.95 / +0.18 | 3 / 6 | -0.75 | +0.48 | +0.158 → +0.212 | -15.9 → -32.7 | 70 (+977) · -595 | 48 (-1285) | ✗ |
| atr15·10/8·NOCAP | 610 · 64 % · +1.48 | +0.47 [-0.64 … +1.56] | +0.84 / +0.20 | 2 / 6 | -0.89 | +1.17 | +0.158 → +0.200 | -15.9 → -34.5 | 70 (+985) · -595 | 55 (-1399) | ✗ |
| atr1h·6/4·NOCAP | 610 · 64 % · +1.41 | +0.39 [-0.66 … +1.49] | +0.45 / +0.35 | 2 / 6 | -0.99 | +2.28 | +0.158 → +0.191 | -15.9 → -36.9 | 73 (+987) · -665 | 46 (-1295) | ✗ |
| atr1h·4/3·NOCAP | 610 · 61 % · +1.37 | +0.35 [-0.54 … +1.24] | +0.11 / +0.52 | 2 / 6 | -0.93 | +1.63 | +0.158 → +0.192 | -15.9 → -34.1 | 44 (+643) · -445 | 62 (-1343) | ✗ |
| atr1h·10/4·NOCAP | 610 · 64 % · +1.34 | +0.32 [-0.72 … +1.41] | +0.29 / +0.34 | 2 / 6 | -1.06 | +1.89 | +0.158 → +0.180 | -15.9 → -36.9 | 73 (+980) · -665 | 46 (-1295) | ✗ |
| atr1h·8/4·NOCAP | 610 · 64 % · +1.33 | +0.31 [-0.73 … +1.39] | +0.25 / +0.35 | 2 / 6 | -1.06 | +1.89 | +0.158 → +0.178 | -15.9 → -36.9 | 73 (+980) · -665 | 46 (-1295) | ✗ |
| atr1h·4/6·NOCAP | 610 · 67 % · +1.30 | +0.28 [-0.95 … +1.50] | +1.10 / -0.29 | 3 / 6 | -1.07 | +4.14 | +0.158 → +0.160 | -15.9 → -53.8 | 99 (+1152) · -849 | 29 (-1167) | ✗ |
| atr15·4/6·NOCAP | 610 · 67 % · +1.28 | +0.26 [-0.49 … +0.99] | +0.18 / +0.32 | 2 / 6 | -0.89 | +1.77 | +0.158 → +0.181 | -15.9 → -29.5 | 40 (+623) · -421 | 47 (-1021) | ✗ |
| atr1h·6/3·NOCAP | 610 · 61 % · +1.25 | +0.23 [-0.70 … +1.14] | -0.03 / +0.42 | 2 / 6 | -1.13 | +2.02 | +0.158 → +0.172 | -15.9 → -33.9 | 44 (+652) · -445 | 64 (-1370) | ✗ |

**ATR cells, the 15m primary set — every cell (Δ/fill · DCR after):**

| cap | TP a×ATR | stop 3× | stop 4× | stop 6× | stop 8× |
|---|---|---|---|---|---|
| CAP | 4 | -0.46 · +0.085 | -0.22 · +0.123 | -0.12 · +0.139 | -0.04 · +0.152 |
| CAP | 6 | -0.48 · +0.081 | -0.22 · +0.123 | -0.09 · +0.143 | -0.01 · +0.156 |
| CAP | 8 | -0.48 · +0.080 | -0.23 · +0.122 | -0.10 · +0.142 | -0.02 · +0.155 |
| CAP | 10 | -0.48 · +0.080 | -0.23 · +0.122 | -0.10 · +0.142 | -0.02 · +0.155 |
| NOCAP | 4 | -0.43 · +0.077 | +0.19 · +0.175 | +0.26 · +0.181 | +0.70 · +0.248 |
| NOCAP | 6 | -0.46 · +0.071 | +0.11 · +0.160 | +0.14 · +0.158 | +0.50 · +0.212 |
| NOCAP | 8 | -0.50 · +0.061 | +0.11 · +0.158 | +0.10 · +0.149 | +0.51 · +0.207 |
| NOCAP | 10 | -0.51 · +0.057 | +0.12 · +0.156 | +0.10 · +0.147 | +0.47 · +0.200 |

**Fixed grid (context; DL 603 / 679 covered fixed levels), top 10 by Δ/fill:**

| cell | N · WR · avg | Δ/fill [95 % day CI] | Δ DESIGN / HOLDOUT | half-yrs + | Δ w/o best 5 % | Δ batch days | DCR before → after | max DD before → after | stopped: saved (Σ) · deeper Σ | new stops (Σ) | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fix·8/12·72h | 610 · 68 % · +1.44 | +0.42 [-0.13 … +0.96] | +0.47 / +0.39 | 6 / 6 | -0.30 | -1.12 | +0.158 → +0.220 | -15.9 → -19.0 | 29 (+416) · -238 | 42 (-748) | ✗ |
| fix·6/12·72h | 610 · 74 % · +1.32 | +0.30 [-0.07 … +0.67] | +0.31 / +0.29 | 5 / 6 | -0.36 | -1.28 | +0.158 → +0.205 | -15.9 → -16.2 | 29 (+386) · -238 | 16 (-285) | ✗ |
| fix·5/12·72h | 610 · 78 % · +1.22 | +0.21 [-0.02 … +0.46] | +0.18 / +0.23 | 4 / 6 | -0.41 | -0.89 | +0.158 → +0.192 | -15.9 → -15.0 | 29 (+365) · -238 | 0 (+0) | ✗ |
| fix·6/12·48h | 610 · 72 % · +1.19 | +0.18 [-0.20 … +0.57] | +0.09 / +0.24 | 4 / 6 | -0.54 | -1.65 | +0.158 → +0.185 | -15.9 → -17.9 | 34 (+418) · -228 | 15 (-268) | ✗ |
| fix·8/12·48h | 610 · 67 % · +1.18 | +0.16 [-0.36 … +0.69] | +0.02 / +0.26 | 3 / 6 | -0.59 | -1.66 | +0.158 → +0.179 | -15.9 → -20.3 | 34 (+441) · -228 | 38 (-679) | ✗ |
| fix·5/12·48h | 610 · 76 % · +1.16 | +0.14 [-0.11 … +0.43] | +0.04 / +0.22 | 3 / 6 | -0.54 | -1.13 | +0.158 → +0.181 | -15.9 → -16.1 | 34 (+399) · -228 | 0 (+0) | ✗ |
| fix·8/10·72h | 610 · 63 % · +1.08 | +0.06 [-0.39 … +0.50] | +0.26 / -0.08 | 5 / 6 | -0.10 | -0.04 | +0.158 → +0.162 | -15.9 → -18.8 | 0 (+0) · +0 | 51 (-803) | ✗ |
| fix·8/8·72h | 610 · 60 % · +1.07 | +0.05 [-0.42 … +0.50] | +0.40 / -0.19 | 5 / 6 | -0.11 | +0.30 | +0.158 → +0.163 | -15.9 → -17.9 | 0 (+0) · +294 | 85 (-1068) | ✗ |
| fix·4/12·72h | 610 · 81 % · +1.05 | +0.03 [-0.27 … +0.36] | +0.02 / +0.04 | 3 / 6 | -0.74 | -0.63 | +0.158 → +0.165 | -15.9 → -14.2 | 46 (+617) · -203 | 0 (+0) | ✗ |
| fix·6/10·72h | 610 · 70 % · +1.02 | +0.01 [-0.26 … +0.25] | +0.11 / -0.07 | 4 / 6 | -0.05 | -0.30 | +0.158 → +0.157 | -15.9 → -17.9 | 0 (+0) · +0 | 21 (-335) | ✗ |

Replica check: fix·5/10·72h Δ = +0.0000 (must be 0). Wider-stop-only check: fix·5/12·72h on fills today did not stop: Σ |Δ| = 0.0000 (must be 0).

Cells passing every pre-registered leg: 0 of 112.

## ④ Before → after for the top cells (whether or not they pass): backtest blocks, master, batch (one size)

| exit | set | N | WR | avg | total % | DCR %/d | max DD | worst day | BE WR | Wilson floor | Kelly@floor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TODAY | ALL | 610 | 74 % | +1.017 | +620.245 | +0.158 | -15.901 | -5.612 | 67 % | 71 % | +0.119 |
| TODAY | DESIGN < 2026 | 251 | 71 % | +0.677 | +169.822 | +0.068 | -13.084 | -5.228 | 67 % | 66 % | -0.008 |
| TODAY | HOLDOUT 2026 | 359 | 76 % | +1.255 | +450.423 | +0.303 | -13.958 | -5.612 | 68 % | 72 % | +0.142 |
| TODAY | PRE-BATCH < 11-18 | 589 | 75 % | +1.098 | +646.473 | +0.170 | -15.901 | -5.277 | 67 % | 71 % | +0.135 |
| TODAY | BATCH DAYS 11-18 → 12-11 | 21 | 62 % | -1.249 | -26.228 | -0.287 | -11.956 | -5.612 | 70 % | 44 % | -0.839 |
| TODAY | master (B24–B27) | 20 | 90 % | +3.417 | +68.339 | +0.660 | -2.490 | -2.490 | 67 % | 74 % | +0.196 |
| TODAY | batch 11-18 → 12-11 | 20 | 65 % | -0.692 | -13.848 | -0.159 | -8.243 | -5.610 | 69 % | 47 % | -0.738 |
| atr15·4/8·NOCAP | ALL | 610 | 72 % | +1.722 | +1050.283 | +0.248 | -28.350 | -18.254 | 64 % | 69 % | +0.124 |
| atr15·4/8·NOCAP | DESIGN < 2026 | 251 | 71 % | +1.706 | +428.285 | +0.171 | -16.996 | -13.014 | 62 % | 66 % | +0.107 |
| atr15·4/8·NOCAP | HOLDOUT 2026 | 359 | 72 % | +1.733 | +621.998 | +0.373 | -28.350 | -18.254 | 65 % | 68 % | +0.080 |
| atr15·4/8·NOCAP | PRE-BATCH < 11-18 | 589 | 72 % | +1.794 | +1056.841 | +0.265 | -28.350 | -18.254 | 64 % | 69 % | +0.134 |
| atr15·4/8·NOCAP | BATCH DAYS 11-18 → 12-11 | 21 | 57 % | -0.312 | -6.559 | -0.150 | -17.597 | -8.057 | 58 % | 40 % | -0.449 |
| atr15·4/8·NOCAP | master (B24–B27) | 20 | 90 % | +9.218 | +184.356 | +1.963 | -0.778 | -0.778 | 51 % | 74 % | +0.465 |
| atr15·4/8·NOCAP | batch 11-18 → 12-11 | 20 | 60 % | -0.760 | -15.204 | -0.247 | -19.983 | -11.292 | 63 % | 42 % | -0.554 |
| atr1h·4/4·NOCAP | ALL | 610 | 65 % | +1.554 | +947.785 | +0.213 | -37.225 | -12.103 | 58 % | 62 % | +0.079 |
| atr1h·4/4·NOCAP | DESIGN < 2026 | 251 | 63 % | +1.317 | +330.544 | +0.117 | -24.265 | -10.442 | 56 % | 57 % | +0.022 |
| atr1h·4/4·NOCAP | HOLDOUT 2026 | 359 | 67 % | +1.719 | +617.240 | +0.361 | -37.225 | -12.103 | 60 % | 62 % | +0.064 |
| atr1h·4/4·NOCAP | PRE-BATCH < 11-18 | 589 | 65 % | +1.586 | +934.277 | +0.219 | -37.225 | -12.103 | 58 % | 62 % | +0.082 |
| atr1h·4/4·NOCAP | BATCH DAYS 11-18 → 12-11 | 21 | 62 % | +0.643 | +13.507 | +0.072 | -15.081 | -6.742 | 60 % | 44 % | -0.384 |
| atr1h·4/4·NOCAP | master (B24–B27) | 20 | 80 % | +6.451 | +129.021 | +1.260 | -8.136 | -8.136 | 61 % | 62 % | +0.037 |
| atr1h·4/4·NOCAP | batch 11-18 → 12-11 | 20 | 60 % | -0.765 | -15.301 | -0.224 | -19.953 | -9.553 | 63 % | 42 % | -0.553 |
| atr15·8/8·NOCAP | ALL | 610 | 65 % | +1.525 | +930.503 | +0.207 | -36.395 | -15.954 | 58 % | 61 % | +0.077 |
| atr15·8/8·NOCAP | DESIGN < 2026 | 251 | 62 % | +1.617 | +405.862 | +0.153 | -19.414 | -13.014 | 54 % | 57 % | +0.059 |
| atr15·8/8·NOCAP | HOLDOUT 2026 | 359 | 66 % | +1.461 | +524.641 | +0.288 | -36.395 | -15.954 | 61 % | 62 % | +0.037 |
| atr15·8/8·NOCAP | PRE-BATCH < 11-18 | 589 | 65 % | +1.598 | +941.382 | +0.220 | -36.395 | -15.954 | 58 % | 62 % | +0.085 |
| atr15·8/8·NOCAP | BATCH DAYS 11-18 → 12-11 | 21 | 52 % | -0.518 | -10.879 | -0.181 | -19.107 | -8.057 | 54 % | 35 % | -0.419 |
| atr15·8/8·NOCAP | master (B24–B27) | 20 | 80 % | +6.546 | +130.921 | +1.291 | -5.694 | -5.694 | 54 % | 62 % | +0.181 |
| atr15·8/8·NOCAP | batch 11-18 → 12-11 | 20 | 55 % | -1.037 | -20.734 | -0.289 | -21.414 | -11.292 | 59 % | 37 % | -0.519 |
| fix·8/12·72h | ALL | 610 | 68 % | +1.435 | +875.447 | +0.220 | -19.031 | -6.871 | 60 % | 65 % | +0.120 |
| fix·8/12·72h | DESIGN < 2026 | 251 | 67 % | +1.142 | +286.751 | +0.108 | -17.961 | -5.391 | 60 % | 62 % | +0.036 |
| fix·8/12·72h | HOLDOUT 2026 | 359 | 69 % | +1.640 | +588.696 | +0.390 | -19.031 | -6.871 | 60 % | 65 % | +0.120 |
| fix·8/12·72h | PRE-BATCH < 11-18 | 589 | 69 % | +1.571 | +925.271 | +0.241 | -17.961 | -6.871 | 60 % | 66 % | +0.139 |
| fix·8/12·72h | BATCH DAYS 11-18 → 12-11 | 21 | 52 % | -2.373 | -49.823 | -0.527 | -15.825 | -6.639 | 63 % | 35 % | -0.769 |
| fix·8/12·72h | master (B24–B27) | 20 | 75 % | +3.368 | +67.361 | +0.638 | -5.884 | -2.995 | 57 % | 57 % | +0.002 |
| fix·8/12·72h | batch 11-18 → 12-11 | 20 | 60 % | -0.758 | -15.157 | -0.175 | -9.433 | -6.637 | 64 % | 42 % | -0.594 |
| fix·6/12·72h | ALL | 610 | 74 % | +1.315 | +802.425 | +0.205 | -16.236 | -6.639 | 66 % | 71 % | +0.142 |
| fix·6/12·72h | DESIGN < 2026 | 251 | 72 % | +0.983 | +246.799 | +0.100 | -13.889 | -4.797 | 66 % | 67 % | +0.030 |
| fix·6/12·72h | HOLDOUT 2026 | 359 | 75 % | +1.548 | +555.626 | +0.375 | -16.236 | -6.639 | 66 % | 72 % | +0.155 |
| fix·6/12·72h | PRE-BATCH < 11-18 | 589 | 75 % | +1.453 | +855.595 | +0.226 | -13.889 | -6.219 | 66 % | 71 % | +0.166 |
| fix·6/12·72h | BATCH DAYS 11-18 → 12-11 | 21 | 57 % | -2.532 | -53.169 | -0.557 | -16.236 | -6.639 | 70 % | 40 % | -1.011 |
| fix·6/12·72h | master (B24–B27) | 20 | 85 % | +3.212 | +64.238 | +0.616 | -2.978 | -2.978 | 67 % | 68 % | +0.016 |
| fix·6/12·72h | batch 11-18 → 12-11 | 20 | 60 % | -1.913 | -38.254 | -0.406 | -13.125 | -6.637 | 70 % | 42 % | -0.922 |

③(c) levels by BTC regime: NOT run — the pre-registered trigger did not fire (bull − bear p 0.92 ≥ 0.05, no switch passed).