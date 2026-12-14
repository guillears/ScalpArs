# THEORY6 ⑮ — EXH entry on EXTREME negative coin funding — result (2026-12-14)

Pre-registration `reports/THEORY6_ADDENDUM5_EXH_EXTREME_FUNDING_2026-12-14_PREREG.md` (common rules: §1 of `reports/THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md`), run exactly as frozen. Research only — no bot / config change.
Script `scripts/THEORY6_EXH_FUNDING_2026-12-14.py` (helpers copied from `scripts/THEORY6_EXH_ENTRY3_2026-12-14.py`, unedited) · data `reports/THEORY6_EXH_FUNDING_2026-12-14_data/` (batch_exh_funding.csv, bt_exh_zones.csv.gz, verdict.json, log_report.txt).

## Theory (from the PREREG)
A deeply negative coin funding rate = shorts crowded and paying to stay in. Crowding alone helped EXH (DL 739 E4), but at the EXTREME the cost and crowding become squeeze fuel → a bid forces covering through the 6 % stop. Prediction: EXH entries with the coin's last settled funding F ≤ −0.10 % are WORSE; worse still at ≤ −0.25 %.

## Prior-study check (from the PREREG)
| DL | what was tested | verdict | new here |
|---|---|---|---|
| 616 | every funding rule (skip / ½ size on adverse funding, budget, time stop, NET TP / SL), all sleeves | refuted | — |
| 739 E4 | crowded COIN shorts on EXH (median splits) | crowded = BETTER (+2.86 / +3.70 vs +0.52 / +0.42) | the extreme TAIL of the coin's own funding |
| 627 | DIST squeeze fuel | not supported | — |
| 694 | BTC funding < 0 (EXH_CROWDED_SHORTS) | armed | coin, not BTC |

## Method
F = the coin's last SETTLED funding rate strictly before the EXH signal (fapi fundingRate history, per settlement, any interval; a settlement exactly at the signal time is excluded). Source: local cache `reports/STATE_EXIT_2026-11-21_data/fund/` (vision monthly + fapi), fapi for fills the cache could not score (gap > interval + 10 min). Spot-check of 4 cached extreme values vs fapi: identical. Zones: F ≤ −0.10 % (main, decides) · ≤ −0.25 % (sensitivity) · F8 = F × 8 ÷ interval h (reported). One hypothesis → two-sided 95 % day-block CI (4,000, seed 14). One-size DCR X = 0.609 (exit day, every calendar day). Real-fill signal = opened_at floored to 15 min; real fills' `entry_funding_rate` (premiumIndex estimate at entry) shown beside F, F decides.

## ① CURRENT BATCH — real EXH fills on today's stack (IN-SAMPLE)

Export scalpars_orders_paper_2026-12-14_16-58-15.csv: 68 closed EXH fills 11-18 → 12-14 (0 open). Today's stack: 55 kept (13 blocked today per B30 today_stack, last row 2026-12-14 08:15:29; 2 later fill(s) not in that file = traded on today's stack, as booked). Booked %, exit-day DCR 11-18 → 12-14 at X = 0.609375. Episodes = pair × UTC day.

Coverage: F scored on 55 / 55 kept fills (100 %; source cache 34, fapi 21); settlement interval 1 h: 6, 4 h: 42, 8 h: 7; median gap last settlement → signal 2.0 h.
F vs the entry_funding_rate stamp (premiumIndex ESTIMATE at entry), 55 fills with both: median F -0.0933 % vs stamp -0.3902 % · Spearman 0.74 · zone ≤ −0.10 % by F 26 / by stamp 38 · same zone side 78 %. F decides.

Batch kept: 55 · 53% · +0.66 · breakeven WR 47% · F min -1.628 % · stamp min -2.000 %

| zone (blocked) | zone N · WR · avg % | rest N · WR · avg % | days | episodes | zone avg 95 % CI | zone − rest 95 % CI | total % before → after | DCR %/day before → after | max DD % | worst day % |
|---|---|---|---|---|---|---|---|---|---|---|
| ⑮ F ≤ −0.10 % (main) | 26 · 58% · +1.41 | 29 · 48% · -0.02 | 15 | 23 | [-0.54, +3.38] | [-1.37, +4.33] | +36.2 → -0.5 | +0.699 → -0.078 | -18.2 → -23.4 | -10.2 → -10.2 |
| ⑮s F ≤ −0.25 % (sens.) | 21 · 67% · +2.41 | 34 · 44% · -0.42 | 13 | 19 | [+0.63, +4.24] | [+0.11, +5.70] | +36.2 → -14.4 | +0.699 → -0.403 | -18.2 → -27.2 | -10.2 → -10.2 |
| F8 ≤ −0.10 % (per-8 h, reported) | 29 · 59% · +1.49 | 26 · 46% · -0.27 | 17 | 25 | [-0.19, +3.29] | [-1.02, +4.70] | +36.2 → -6.9 | +0.699 → -0.220 | -18.2 → -23.4 | -10.2 → -10.2 |
| F8 ≤ −0.25 % (per-8 h, reported) | 26 · 58% · +1.42 | 29 · 48% · -0.02 | 15 | 22 | [-0.28, +3.15] | [-1.22, +4.13] | +36.2 → -0.6 | +0.699 → -0.081 | -18.2 → -20.2 | -10.2 → -10.2 |
| stamp ≤ −0.10 % (estimate, shown) | 38 · 53% · +0.61 | 17 · 53% · +0.77 | 20 | 33 | [-1.01, +2.40] | [-4.12, +3.94] | +36.2 → +13.1 | +0.699 → +0.225 | -18.2 → -12.0 | -10.2 → -7.4 |

Batch dose (F, kept fills):

| F bucket (%) | N · WR · avg % | days | episodes | 95 % CI of avg | total % |
|---|---|---|---|---|---|
| > 0 | 9 · 56% · +0.59 | 8 | 9 | [-2.80, +4.00] | +5.3 |
| 0 … −0.03 | 13 · 38% · -1.06 | 11 | 12 | [-4.01, +2.27] | -13.8 |
| −0.03 … −0.10 | 7 · 57% · +1.14 | 6 | 6 | [-2.54, +4.80] | +8.0 |
| −0.10 … −0.25 | 5 · 20% · -2.78 | 4 | 4 | [-6.03, +3.40] | -13.9 |
| ≤ −0.25 | 21 · 67% · +2.41 | 13 | 19 | [+0.63, +4.24] | +50.5 |

MIRA 12-14 (IN-SAMPLE, motivating, never deciding): #165 16:15 F -0.180 % (4 h) · stamp -0.447 % · kept True → -6.08 %; #161 15:15 F -0.028 % (4 h) · stamp -0.123 % · kept True → -5.91 %
Batch without the MIRA 12-14 pair: zone ≤ −0.10 % 25 · 60% · +1.71 vs rest 28 · 50% · +0.19.

## ③ BACKTEST — the 1,672 kept EXH fills, today's exit (w7) — DECIDES

Kept 1672 · 52% · +1.16 · 585 days · 1166 episodes · breakeven WR 41.9% · calendar 2024-06-02 → 2026-11-16. Coverage: F scored on 1672 / 1672 (100.0 %; source cache 1627, fapi 45); interval 1 h: 57, 2 h: 4, 4 h: 1160, 8 h: 451. Unscored fills count as REST (listed in the dose table). F quantiles: 1 % -2.000 · 5 % -1.254 · median -0.0165 %.

| zone (blocked) | zone N · WR · avg % | rest N · WR · avg % | days | episodes | zone avg 95 % CI | zone − rest 95 % CI | total % before → after | DCR %/day before → after | max DD % | worst day % |
|---|---|---|---|---|---|---|---|---|---|---|
| ⑮ F ≤ −0.10 % (main) | 567 · 53% · +1.25 | 1105 · 51% · +1.12 | 317 | 414 | [+0.76, +1.76] | [-0.44, +0.72] | +1945.7 → +1239.1 | +1.180 → +0.754 | -42.3 → -41.2 | -23.3 → -23.3 |

### Sensitivity and the per-8 h normalised version (reported, not decisive)

| zone (blocked) | zone N · WR · avg % | rest N · WR · avg % | days | episodes | zone avg 95 % CI | zone − rest 95 % CI | total % before → after | DCR %/day before → after | max DD % | worst day % |
|---|---|---|---|---|---|---|---|---|---|---|
| ⑮s F ≤ −0.25 % (sens.) | 411 · 54% · +1.31 | 1261 · 51% · +1.11 | 258 | 314 | [+0.70, +1.94] | [-0.48, +0.88] | +1945.7 → +1405.4 | +1.180 → +0.853 | -42.3 → -38.0 | -23.3 → -23.3 |
| F8 ≤ −0.10 % (per-8 h) | 658 · 53% · +1.25 | 1014 · 51% · +1.10 | 348 | 477 | [+0.78, +1.74] | [-0.46, +0.77] | +1945.7 → +1120.1 | +1.180 → +0.679 | -42.3 → -34.6 | -23.3 → -23.3 |
| F8 ≤ −0.25 % (per-8 h) | 506 · 55% · +1.42 | 1166 · 51% · +1.05 | 297 | 373 | [+0.91, +1.96] | [-0.27, +1.01] | +1945.7 → +1226.4 | +1.180 → +0.737 | -42.3 → -42.7 | -23.3 → -23.3 |

### DESIGN / HOLDOUT and half-years (zone N · WR · avg vs rest avg)

| zone | DESIGN | HOLDOUT | 2024-H1 | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|
| ⑮ F ≤ −0.10 % (main) | 118 · 48% · +0.79 vs +1.10 | 449 · 54% · +1.37 vs +1.13 | 2 · 0% · -3.77 vs +2.67 | 27 · 44% · +0.34 vs +1.48 | 89 · 51% · +1.02 vs +0.30 | 166 · 52% · +1.10 vs +0.96 | 162 · 54% · +1.39 vs +1.20 | 121 · 59% · +1.70 vs +1.27 |
| ⑮s F ≤ −0.25 % (sens.) | 83 · 49% · +0.78 vs +1.07 | 328 · 55% · +1.45 vs +1.13 | 1 · 0% · -3.99 vs +2.28 | 20 · 50% · +0.97 vs +1.38 | 62 · 50% · +0.79 vs +0.52 | 106 · 55% · +1.45 vs +0.88 | 132 · 54% · +1.39 vs +1.24 | 90 · 58% · +1.54 vs +1.36 |
| F8 ≤ −0.10 % (per-8 h) | 132 · 45% · +0.50 vs +1.23 | 526 · 55% · +1.44 vs +1.05 | 2 · 0% · -3.77 vs +2.67 | 28 · 43% · +0.22 vs +1.50 | 102 · 47% · +0.66 vs +0.55 | 198 · 53% · +1.17 vs +0.89 | 176 · 52% · +1.25 vs +1.36 | 152 · 61% · +2.03 vs +1.05 |
| F8 ≤ −0.25 % (per-8 h) | 100 · 52% · +1.14 vs +0.98 | 406 · 55% · +1.49 vs +1.08 | 1 · 0% · -3.99 vs +2.28 | 22 · 55% · +1.51 vs +1.32 | 77 · 52% · +1.10 vs +0.32 | 138 · 54% · +1.38 vs +0.85 | 150 · 53% · +1.36 vs +1.25 | 118 · 59% · +1.79 vs +1.24 |

### Expectancy-bar legs on the BLOCKED cohort (1×, backtest)

| zone | ① WR < BE | ② avg < 0 @95 % | ③ ≥ 8 days · no day/pair ≥ 50 % | ④ N ≥ 15 | DESIGN & HOLDOUT avg < 0 | worse ≥ 2/3 half-years (≥ 10 zone) | PASS |
|---|---|---|---|---|---|---|---|
| ⑮ F ≤ −0.10 % (main) | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| ⑮s F ≤ −0.25 % (sens.) (not decisive) | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| F8 ≤ −0.10 % (per-8 h) (not decisive) | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| F8 ≤ −0.25 % (per-8 h) (not decisive) | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
- ⑮ F ≤ −0.10 % (main): zone WR 53% vs BE 42% · zone avg CI [+0.76, +1.76] · days 317 · top day 2% / pair 3% of the zone gross loss · DESIGN / HOLDOUT avg +0.79 / +1.37 · half-years ≥ 10 zone fills worse: 2024-H2 ✓, 2025-H1 ✗, 2025-H2 ✗, 2026-H1 ✗, 2026-H2 ✗
- ⑮s F ≤ −0.25 % (sens.): zone WR 54% vs BE 42% · zone avg CI [+0.70, +1.94] · days 258 · top day 2% / pair 3% of the zone gross loss · DESIGN / HOLDOUT avg +0.78 / +1.45 · half-years ≥ 10 zone fills worse: 2024-H2 ✓, 2025-H1 ✗, 2025-H2 ✗, 2026-H1 ✗, 2026-H2 ✗
- F8 ≤ −0.10 % (per-8 h): zone WR 53% vs BE 42% · zone avg CI [+0.78, +1.74] · days 348 · top day 3% / pair 2% of the zone gross loss · DESIGN / HOLDOUT avg +0.50 / +1.44 · half-years ≥ 10 zone fills worse: 2024-H2 ✓, 2025-H1 ✗, 2025-H2 ✗, 2026-H1 ✓, 2026-H2 ✗
- F8 ≤ −0.25 % (per-8 h): zone WR 55% vs BE 42% · zone avg CI [+0.91, +1.96] · days 297 · top day 3% / pair 3% of the zone gross loss · DESIGN / HOLDOUT avg +1.14 / +1.49 · half-years ≥ 10 zone fills worse: 2024-H2 ✗, 2025-H1 ✗, 2025-H2 ✗, 2026-H1 ✗, 2026-H2 ✗

### Dose table — F (last settled, per settlement)

| F bucket (%) | N · WR · avg % | days | episodes | 95 % CI of avg | total % |
|---|---|---|---|---|---|
| > 0 | 669 · 51% · +1.09 | 334 | 527 | [+0.67, +1.54] | +732.0 |
| 0 … −0.03 | 262 · 49% · +0.85 | 183 | 218 | [+0.19, +1.52] | +222.3 |
| −0.03 … −0.10 | 174 · 55% · +1.64 | 127 | 148 | [+0.72, +2.50] | +284.8 |
| −0.10 … −0.25 | 156 · 51% · +1.07 | 124 | 133 | [+0.14, +2.01] | +166.3 |
| ≤ −0.25 | 411 · 54% · +1.31 | 258 | 314 | [+0.70, +1.94] | +540.3 |

### Dose table — F8 (per-8 h normalised, reported)

| F8 bucket (%) | N · WR · avg % | days | episodes | 95 % CI of avg | total % |
|---|---|---|---|---|---|
| > 0 | 669 · 51% · +1.09 | 334 | 527 | [+0.67, +1.54] | +732.0 |
| 0 … −0.03 | 181 · 50% · +0.89 | 137 | 148 | [+0.10, +1.69] | +160.2 |
| −0.03 … −0.10 | 164 · 53% · +1.39 | 126 | 145 | [+0.48, +2.32] | +227.8 |
| −0.10 … −0.25 | 152 · 47% · +0.70 | 112 | 131 | [-0.33, +1.74] | +106.4 |
| ≤ −0.25 | 506 · 55% · +1.42 | 297 | 373 | [+0.91, +1.96] | +719.3 |

Zone ≤ −0.10 % composition: 202 pairs · interval 1 h: 50, 2 h: 2, 4 h: 400, 8 h: 115 · exits TP 295, STOP 265, TIME 7 (rest: TP 542, STOP 534, TIME 29)
## Meaning
- **Coverage:** F scored on 100 % of fills (batch 55 / 55, backtest 1,672 / 1,672). Extreme funding is common on EXH coins (pumped alts): 34 % of backtest fills and 47 % of batch fills sit at ≤ −0.10 %.
- **Stamp vs F:** the entry stamp is an ESTIMATE of the next settlement and runs far more negative than the last settled rate (batch median −0.39 % vs −0.09 %); the two agree on the zone side 78 % of the time. MIRA #161 was in the zone only by the stamp (F −0.028 %); #165 was in by both (F −0.18 %).
- **Batch (in-sample, 55 fills):** the zone is BETTER, not worse (+1.41 vs −0.02 %; at ≤ −0.25 % +2.41 vs −0.42, CI above 0). Blocking it would take the batch from +36.2 % to −0.5 % (DCR +0.70 → −0.08 %/day). The one losing bucket (−0.10 … −0.25 %, 5 fills, includes MIRA #165) is N = 5 noise; the same bucket in the backtest is +1.07 (CI above 0).
- **Backtest (decides):** zone 567 · 53 % · +1.25 vs rest +1.12 — profitable and slightly better, zone − rest CI [−0.44, +0.72] spans 0. Every expectancy-bar leg that measures harm fails (WR 53 % > BE 42 %, zone avg CI [+0.76, +1.76] > 0, DESIGN +0.79 / HOLDOUT +1.37, worse in only 1 of 5 half-years with ≥ 10 zone fills). Blocking it cuts DCR +1.18 → +0.75 %/day with max DD ≈ unchanged (−42.3 → −41.2). The sensitivity (≤ −0.25 %) and both per-8 h versions read the same. Dose: no monotone harm — every F bucket is profitable (+0.85 … +1.64), the most negative bucket +1.31.

## Verdict — REFUTED (no filter, no size information)
The squeeze-fuel prediction fails on both cohorts: extreme negative coin funding does not make EXH worse — it is profitable at every cut and, if anything, slightly better (consistent with DL 739 E4). It is not size information either: the zone is not "worse-but-profitable", and its edge over the rest is not significant (CI spans 0), so no up-size claim. MIRA 12-14 was a squeeze on a coin whose stamp read extreme, not a pattern: the 2-year record of 567 such entries is +1.25 / fill. No change.
