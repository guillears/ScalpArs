# EXH / DIST — lower the TP after X hours (2026-12-19)

Pre-registration: `reports/SHORT_TP_DECAY_2026-12-19_PREREG.md` (unchanged). Code: `scripts/SHORT_TP_DECAY_2026-12-19.py`. Δ = decay − today on the same walker, net % per fill, no funding in the walks. %/day = daily compound at size 0.61.

## DIST backtest (today's stack) — 1493 fills (0 dropped: walk exit kind ≠ the THEORY6 study's) · |walk − study net| median 0.00 (the study's net carries funding; the walks do not)

Today's exit on these fills: avg +1.09 · exits {'STOP': 844, 'TP': 526, 'TIME': 123} · median hold TP 1.6 h vs STOP 0.4 h.

| cell (after X h → TP L) | changed fills | saved (Δ>0) · Σ | cut (Δ<0) · Σ | Δ / fill | interval (Bonferroni 99.58 %) | half-years Δ>0 | Σ Δ w/o best 5 % | %/day +0.682 → | max DD -54.9 → | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 h → 5 % | 421 | 120 · +818.4 | 301 · -1181.4 | -0.243 | -0.466 … -0.019 | 1/7 | -601.7 | +0.533 | -46.3 | fail |
| 2 h → 3 % | 472 | 152 · +1000.3 | 320 · -1542.5 | -0.363 | -0.610 … -0.099 | 0/7 | -796.1 | +0.450 | -51.9 | fail |
| 2 h → 1 % | 512 | 186 · +1113.5 | 326 · -1712.9 | -0.401 | -0.654 … -0.137 | 0/7 | -871.5 | +0.426 | -47.9 | fail |
| 4 h → 5 % | 330 | 101 · +619.0 | 229 · -821.7 | -0.136 | -0.303 … +0.047 | 1/7 | -385.8 | +0.605 | -47.6 | fail |
| 4 h → 3 % | 360 | 117 · +683.3 | 243 · -1031.8 | -0.233 | -0.429 … -0.039 | 1/7 | -544.2 | +0.536 | -48.4 | fail |
| 4 h → 1 % | 392 | 147 · +806.1 | 245 · -1140.5 | -0.224 | -0.422 … -0.013 | 2/7 | -548.1 | +0.546 | -46.6 | fail |
| 8 h → 5 % | 231 | 82 · +367.3 | 149 · -477.4 | -0.074 | -0.201 … +0.069 | 2/7 | -244.6 | +0.642 | -46.6 | fail |
| 8 h → 3 % | 251 | 88 · +379.5 | 163 · -607.8 | -0.153 | -0.289 … -0.005 | 1/7 | -367.0 | +0.586 | -47.9 | fail |
| 8 h → 1 % | 276 | 109 · +484.1 | 167 · -648.0 | -0.110 | -0.263 … +0.060 | 2/7 | -309.8 | +0.619 | -46.3 | fail |
| 12 h → 5 % | 179 | 63 · +233.0 | 116 · -313.7 | -0.054 | -0.150 … +0.040 | 1/7 | -174.0 | +0.648 | -51.0 | fail |
| 12 h → 3 % | 202 | 76 · +270.1 | 126 · -393.2 | -0.082 | -0.195 … +0.035 | 0/7 | -220.6 | +0.631 | -46.7 | fail |
| 12 h → 1 % | 210 | 78 · +274.6 | 132 · -428.1 | -0.103 | -0.213 … +0.015 | 0/7 | -249.5 | +0.617 | -46.2 | fail |

## EXH backtest (today's stack) — 1649 fills (0 dropped: walk exit kind ≠ the THEORY6 study's) · |walk − study net| median 0.00 (the study's net carries funding; the walks do not)

Today's exit on these fills: avg +1.20 · exits {'TP': 830, 'STOP': 783, 'TIME': 36} · median hold TP 2.1 h vs STOP 1.1 h.

| cell (after X h → TP L) | changed fills | saved (Δ>0) · Σ | cut (Δ<0) · Σ | Δ / fill | interval (Bonferroni 99.58 %) | half-years Δ>0 | Σ Δ w/o best 5 % | %/day +1.205 → | max DD -42.3 → | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 h → 5 % | 524 | 82 · +633.9 | 442 · -850.5 | -0.131 | -0.279 … +0.021 | 1/6 | -496.7 | +1.083 | -41.2 | fail |
| 2 h → 3 % | 590 | 132 · +993.5 | 458 · -1531.5 | -0.326 | -0.518 … -0.127 | 1/6 | -823.5 | +0.877 | -47.2 | fail |
| 2 h → 1 % | 646 | 186 · +1184.4 | 460 · -1934.5 | -0.455 | -0.688 … -0.248 | 1/6 | -1044.0 | +0.740 | -54.1 | fail |
| 4 h → 5 % | 309 | 49 · +307.1 | 260 · -483.2 | -0.107 | -0.208 … +0.003 | 0/6 | -329.8 | +1.102 | -39.7 | fail |
| 4 h → 3 % | 352 | 80 · +536.4 | 272 · -840.4 | -0.184 | -0.344 … -0.028 | 1/6 | -471.7 | +1.022 | -39.9 | fail |
| 4 h → 1 % | 384 | 111 · +656.6 | 273 · -1018.2 | -0.219 | -0.383 … -0.060 | 0/6 | -531.6 | +0.987 | -41.8 | fail |
| 8 h → 5 % | 135 | 27 · +119.9 | 108 · -193.8 | -0.045 | -0.109 … +0.024 | 1/6 | -141.9 | +1.163 | -43.0 | fail |
| 8 h → 3 % | 155 | 34 · +178.1 | 121 · -342.2 | -0.099 | -0.175 … -0.015 | 1/6 | -233.1 | +1.104 | -43.7 | fail |
| 8 h → 1 % | 162 | 38 · +190.6 | 124 · -414.1 | -0.136 | -0.228 … -0.043 | 1/6 | -290.2 | +1.064 | -43.3 | fail |
| 12 h → 5 % | 75 | 18 · +47.4 | 57 · -97.1 | -0.030 | -0.065 … +0.013 | 2/6 | -82.3 | +1.175 | -42.3 | fail |
| 12 h → 3 % | 96 | 28 · +115.8 | 68 · -173.1 | -0.035 | -0.093 … +0.030 | 3/6 | -99.5 | +1.172 | -42.3 | fail |
| 12 h → 1 % | 101 | 31 · +117.3 | 70 · -213.8 | -0.059 | -0.124 … +0.014 | 2/6 | -137.9 | +1.147 | -39.9 | fail |

## DISTRIBUTION_SHORT — current batch on today's filters: 27 fills · parity walk vs booked median |gap| 0.11 (booked carries funding)

| cell (after X h → TP L) | changed fills | saved (Δ>0) · Σ | cut (Δ<0) · Σ | Δ / fill | interval (90 %) | Σ Δ w/o best 5 % | %/day +0.033 → | max DD -17.1 → | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 2 h → 5 % | 9 | 3 · +32.5 | 6 · -24.9 | +0.284 | -0.963 … +1.657 | -5.3 | +0.206 | -12.6 | better |
| 2 h → 3 % | 9 | 3 · +28.5 | 6 · -29.5 | -0.037 | -1.300 … +1.316 | -13.9 | +0.043 | -12.6 | worse |
| 2 h → 1 % | 12 | 6 · +45.2 | 6 · -31.5 | +0.507 | -0.959 … +2.030 | +0.8 | +0.342 | -11.8 | better |
| 4 h → 5 % | 3 | 1 · +8.5 | 2 · -6.0 | +0.093 | -0.441 … +0.677 | -6.0 | +0.089 | -17.1 | better |
| 4 h → 3 % | 3 | 1 · +6.5 | 2 · -7.9 | -0.052 | -0.605 … +0.479 | -7.9 | +0.015 | -17.1 | worse |
| 4 h → 1 % | 6 | 4 · +26.0 | 2 · -7.9 | +0.673 | -0.150 … +1.624 | +10.6 | +0.408 | -13.1 | better |
| 8 h → 5 % | 1 | 0 · +0.0 | 1 · -5.0 | -0.185 | -0.517 … +0.000 | +0.0 | -0.059 | -17.1 | worse |
| 8 h → 3 % | 1 | 0 · +0.0 | 1 · -5.7 | -0.212 | -0.591 … +0.000 | +0.0 | -0.072 | -17.1 | worse |
| 8 h → 1 % | 2 | 1 · +7.1 | 1 · -5.7 | +0.053 | -0.423 … +0.620 | -5.7 | +0.071 | -17.1 | better |
| 12 h → 5 % | 1 | 0 · +0.0 | 1 · -0.9 | -0.033 | -0.092 … +0.000 | +0.0 | +0.017 | -17.1 | worse |
| 12 h → 3 % | 1 | 0 · +0.0 | 1 · -0.9 | -0.033 | -0.092 … +0.000 | +0.0 | +0.017 | -17.1 | worse |
| 12 h → 1 % | 1 | 0 · +0.0 | 1 · -0.9 | -0.033 | -0.092 … +0.000 | +0.0 | +0.017 | -17.1 | worse |

## EXHAUSTION_SHORT — current batch on today's filters: 61 fills · parity walk vs booked median |gap| 0.09 (booked carries funding)

| cell (after X h → TP L) | changed fills | saved (Δ>0) · Σ | cut (Δ<0) · Σ | Δ / fill | interval (90 %) | Σ Δ w/o best 5 % | %/day +1.223 → | max DD -17.9 → | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 2 h → 5 % | 16 | 2 · +21.2 | 14 · -27.9 | -0.109 | -0.536 … +0.388 | -17.4 | +1.138 | -14.2 | worse |
| 2 h → 3 % | 18 | 4 · +22.4 | 14 · -42.7 | -0.333 | -0.860 … +0.204 | -30.6 | +0.870 | -17.3 | worse |
| 2 h → 1 % | 21 | 6 · +40.0 | 15 · -50.2 | -0.167 | -0.821 … +0.503 | -20.5 | +1.083 | -12.0 | worse |
| 4 h → 5 % | 11 | 1 · +10.8 | 10 · -19.9 | -0.150 | -0.470 … +0.220 | -19.9 | +1.066 | -19.9 | worse |
| 4 h → 3 % | 13 | 3 · +13.3 | 10 · -27.4 | -0.232 | -0.602 … +0.156 | -24.2 | +0.970 | -20.3 | worse |
| 4 h → 1 % | 13 | 3 · +13.1 | 10 · -30.1 | -0.280 | -0.702 … +0.121 | -27.1 | +0.913 | -20.3 | worse |
| 8 h → 5 % | 6 | 1 · +10.8 | 5 · -7.9 | +0.047 | -0.201 … +0.402 | -7.9 | +1.302 | -19.8 | better |
| 8 h → 3 % | 8 | 3 · +12.2 | 5 · -12.9 | -0.011 | -0.300 … +0.325 | -10.1 | +1.229 | -21.4 | worse |
| 8 h → 1 % | 8 | 2 · +11.1 | 6 · -15.3 | -0.070 | -0.364 … +0.276 | -13.6 | +1.160 | -22.0 | worse |
| 12 h → 5 % | 3 | 0 · +0.0 | 3 · -4.2 | -0.069 | -0.163 … -0.003 | -4.0 | +1.143 | -18.9 | worse |
| 12 h → 3 % | 6 | 3 · +11.6 | 3 · -7.5 | +0.066 | -0.186 … +0.365 | -4.7 | +1.315 | -19.6 | better |
| 12 h → 1 % | 6 | 3 · +8.5 | 3 · -7.5 | +0.016 | -0.210 … +0.268 | -6.2 | +1.255 | -19.6 | better |

## Verdict

- DIST: 0 of 12 cells pass · best Δ / fill 12_5 -0.054
- EXH: 0 of 12 cells pass · best Δ / fill 12_5 -0.030

## What it means
- **Winners are not faster; losers are.** Backtest median hold: TP 1.4 h vs stop 0.4 h for DIST, 2.1 h vs 1.1 h for EXH. A trade still open after X hours has a HIGHER expected final than a fresh one (DIST +3.1 at 1 h → +4.6 at 12 h; EXH +2.0 → +3.7), because the fast losers have already left. Lowering the TP late sells exactly those slow winners early.
- **All 24 backtest cells lose (Δ −0.03 … −0.46 / fill), and none is positive in more than 3 of the 6–7 half-years.** For every saved trade (touched L late, then stopped) about 1.6–5 trades are cut that would have gone on to the full TP or a positive 24 h exit. Roughly: the later and higher the line, the smaller the loss — never a gain.
- **Batch (today's filters, real fills).**
  - EXH: worse in 9 of 12 cells.
  - DIST: better in 5 of 12 cells, most in 2 h / 4 h → 1 % (+0.5 / +0.7 per fill on 12 / 6 changed fills, 90 % intervals include 0) — the opposite of DIST's backtest for those cells (−0.40 / −0.22, 0 / 7 and 2 / 7 half-years). This is the same "take a small profit" family refuted on DIST in DL 603 / 645 / 728 / 732. Not an observe line: no cell passes, and a batch-only bump on ~10 changed fills is what luck produces.

## Notes (deep review)
- Parity: outcome kind vs the THEORY6 study on every fill (0 mismatches). The first run also dropped |net gap| > 0.5, which removed 84 long-hold DIST fills whose gap was funding only (the study's net carries funding, the walks do not); they are back in. Decay was worse on them, so the verdict did not move.
- EXH walker = the THEORY6 / B29 walk_exh: TP on a low strictly beyond the line with no 0.05 % through (the PREREG text says 0.05 % through — that applies to DIST and the batch walks).
- EXH batch = 61 fills (export minus the today's-stack blocked set) vs 60 in DL 790's batch table (today_stack + later fills): one fill differs between the two builds.

## Verdict
**FAIL — 0 / 24 cells, NO CHANGE, no observe line.** It joins DL 753's "exit line CLOSED for DIST and EXH". Re-open only with a new in-trade data source (DL 753's condition).
