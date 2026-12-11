# B29 — quick take profit ("exit at +X if it trades within T min") on WILLY_HT and WILLY — 2026-12-11

> Label note: in this report "B28" = fills 11-18 → 12-09 and "B29" = only the fills 12-09 → 12-11 (incl. RIVER); in the other B29_* reports "B29" = the whole 11-18 → 12-11 batch. Pooled the HT numbers agree: 22 · +3.23.

Operator 12-11: *"What about fast TP for HT and Willy?"* — the same speed test as FLATBASE / DIST / EXH today. Research only, no bot change. Script `scripts/B29_HT_WILLY_QUICKTP_2026-12-11.py`; per-fill table `reports/B29_HT_WILLY_QUICKTP_2026-12-11_data/cohort.csv`.

## 0 · Prior-study check (DECISION_LOG + reports grep: quick / fast / within N min / speed × WILLY / HT)

| exit tested | where | verdict | conditional on speed? |
|---|---|---|---|
| WILLY TP 1.0 → 1.25, cap 120 → 90 min | DL 281 | shipped | no |
| WILLY V2b target max(+1.25, min(+8, net at spike high × 0.99)) + late TP +0.25 from 30 min | DL 356 / 358 | shipped (today) | no |
| WILLY TP +0.3 / close at 30 min / TP +0.25 after 30 | reports/WILLY_TP03_CAP30_MASTER.txt (10-13) | late TP kept, TP +0.3 lost | no (time only) |
| WILLY TP +2 | DL 304 (10-16) | not registered | no |
| WILLY RUNNER past the target (2 × ATR, +0.10 floor) | DL 541 | shipped in paper (today) | no |
| HT / WILLY stop width, WILLY +8 TP cap | DL 546 | HT wider-stop watch; cap kept | no |
| HT exit grid (40 TP × stop × hold cells) + timing rules R1–R3 | DL 600 | KEEP — 0 cells positive on both halves | no (entry timing only) |
| HT TP 5 → 6 | DL 608 | shipped (today) | no |
| HT runner / runner-surge (don't sell at TP) | DL 636 / 638 | observe | no |
| HT stall / fixed TP 3 / 4 / 4.5 / NEWHIGH | reports/HT_THEORY_EXIT_2026-11-21 | refuted | no (stall after +X, not speed to +X) |
| WILLY_TIMECAP | DL 696 | retired | no |
| Route B order-flow exit (HT) | DL 716 | retired | no |
| FB / DIST / EXH quick TP (this test) | DL 721 · B29 FB §9 · DIST addendum · EXH §8 | FB / DIST observe lines; EXH refuted | yes — other sleeves |

**New in this ask:** a take profit CONDITIONAL on how fast +X prints was never tested on HT or WILLY (confirmed). Everything else is re-used machinery.

## 1 · Cohorts (today's stack, one size 0.914 = 0.75 × 0.24375 × 5)

| sleeve | block | N · WR · avg % (today) | ticks read |
|---|---|---|---|
| WILLY_HT | B25 | 8 · 88% · +4.92 | 8 / 8 |
| WILLY_HT | B26 | 5 · 80% · +3.99 | 5 / 5 |
| WILLY_HT | B28 | 19 · 74% · +3.32 | 19 / 19 |
| WILLY_HT | B29 | 3 · 67% · +2.66 | 3 / 3 |
| WILLY_HT | pooled | 35 · 77% · +3.73 | 35 / 35 |
| WILLY | B19 | 3 · 100% · +1.40 | 3 / 3 |
| WILLY | B20 | 1 · 100% · +6.60 | 1 / 1 |
| WILLY | B22 | 5 · 100% · +1.38 | 5 / 5 |
| WILLY | B23 | 1 · 100% · +1.25 | 1 / 1 |
| WILLY | B24 | 1 · 100% · +7.42 | 1 / 1 |
| WILLY | B25 | 6 · 100% · +1.08 | 6 / 6 |
| WILLY | B26 | 4 · 75% · -0.00 | 4 / 4 |
| WILLY | B27 | 3 · 67% · -0.27 | 3 / 3 |
| WILLY | B28 | 4 · 100% · +5.85 | 4 / 4 |
| WILLY | pooled | 28 · 93% · +1.98 | 28 / 28 |

MARKET_CRASH (DL 693) removed: WILLY B28 6, WILLY_HT B28 8. B28 HT after = 19 · 74% · +3.32 (review: 19 · 74 % · +3.32); B28 WILLY after = 4 · 100% · +5.85 (review: 4 · 100 % · +5.85).
Unpriced (no futures ticks; never counted, Δ = 0): none. Median 5530 trades in the first 5 min. 3 HT B28 rows are ADMITTED refusals (DL 678 0.7 cut): entry modelled at the first futures trade at the refusal time; their +6 is the review's upper bound.

## WILLY_HT

### a · Path decomposition (path_labels on the traded path; group on today's %) and speed — minutes to the first trade through +1 / +2 / +3 % (before the stop)

| group | N | Σ today % | acct % (one size) | +1 % reached (median min) | +2 % | +3 % | +1 ≤ 1 min | +1 ≤ 2 min | +2 ≤ 2 min | +1 ≤ 5 min |
|---|---|---|---|---|---|---|---|---|---|---|
| CAPTURED | 16 | +97.5 | +89.1 | 16 (1.8) | 16 (7.9) | 16 (13.3) | 4 | 9 | 4 | 11 |
| LEFT_ON_TABLE | 7 | +42.1 | +38.4 | 7 (1.8) | 7 (2.9) | 7 (6.9) | 2 | 4 | 2 | 5 |
| GAVE_BACK | 6 | -24.9 | -22.7 | 6 (8.2) | 5 (13.8) | 1 (6.8) | 1 | 1 | 0 | 3 |
| NEVER_WORKED | 1 | -4.1 | -3.7 | 0 (–) | 0 (–) | 0 (–) | 0 | 0 | 0 | 0 |
| STOPPED_RECOVERED | 1 | -4.1 | -3.7 | 0 (–) | 0 (–) | 0 (–) | 0 | 0 | 0 | 0 |
| PENDING | 1 | +6.0 | +5.5 | 1 (0.3) | 1 (0.7) | 1 (2.3) | 1 | 1 | 1 | 1 |
| ADMITTED (no fill) | 3 | +18.0 | +16.5 | 3 (1.2) | 3 (6.9) | 3 (9.9) | 1 | 2 | 1 | 3 |

Entry-side loss -7.5 acct % vs exit-side (GAVE_BACK) -22.7 → **EXIT first**. Median minutes to +1 %: winners 1.8 (27 / 27 reach it) vs losers 8.2 (6 / 8); +1 % within 1 min: winners 8 / 27 · losers 1 / 8.

### b · Rule grid on the real kept fills — exit at +X if reached within T min (X < TP 6 always) (pooled; cell = fires · losers saved Σ (n) · winners cut Σ (n) · **Σ Δ pts**)

| X \ T | 1 min | 2 min | 5 min | 15 min | 60 min |
|---|---|---|---|---|---|
| +1 | 9 · +5.0 (1) · -40.7 (8) · **-35.6** | 17 · +5.0 (1) · -82.6 (16) · **-77.6** | 23 · +15.0 (3) · -102.9 (20) · **-87.9** | 32 · +25.4 (5) · -138.4 (27) · **-113.0** | 33 · +30.4 (6) · -138.4 (27) · **-108.0** |
| +2 | 5 · +0.0 (0) · -20.4 (5) · **-20.4** | 8 · +0.0 (0) · -32.6 (8) · **-32.6** | 14 · +12.1 (2) · -50.4 (12) · **-38.3** | 29 · +24.4 (4) · -103.3 (25) · **-78.8** | 32 · +30.5 (5) · -111.4 (27) · **-81.0** |
| +3 | 3 · +0.0 (0) · -9.2 (3) · **-9.2** | 4 · +0.0 (0) · -12.3 (4) · **-12.3** | 8 · +0.0 (0) · -24.7 (8) · **-24.7** | 23 · +7.0 (1) · -67.7 (22) · **-60.7** | 27 · +7.0 (1) · -79.9 (26) · **-72.9** |
| +4 | 1 · +0.0 (0) · -2.1 (1) · **-2.1** | 3 · +0.0 (0) · -6.2 (3) · **-6.2** | 5 · +0.0 (0) · -10.4 (5) · **-10.4** | 17 · +0.0 (0) · -35.3 (17) · **-35.3** | 22 · +0.0 (0) · -45.7 (22) · **-45.7** |
| +5 | 1 · +0.0 (0) · -1.1 (1) · **-1.1** | 2 · +0.0 (0) · -2.1 (2) · **-2.1** | 3 · +0.0 (0) · -3.3 (3) · **-3.3** | 10 · +0.0 (0) · -10.8 (10) · **-10.8** | 19 · +0.0 (0) · -20.5 (19) · **-20.5** |

Best cell (picked in-sample): +5 within 1 min, Σ Δ -1.07 pts → after a 30–50 % in-sample haircut -0.53 … -0.75. Operator cell +1 within 1 min: Σ Δ -35.63

| block | N | today avg | rule avg | Σ Δ pts | fires (saved / cut) | DCR one size today → rule (%/day) |
|---|---|---|---|---|---|---|
| best (+5 / 1) · B25 | 8 | +4.92 | +4.79 | -1.07 | 1 (0 / 1) | +1.74 → +1.69 |
| best (+5 / 1) · B26 | 5 | +3.99 | +3.99 | +0.00 | 0 (0 / 0) | +4.46 → +4.46 |
| best (+5 / 1) · B28 | 19 | +3.32 | +3.32 | +0.00 | 0 (0 / 0) | +2.50 → +2.50 |
| best (+5 / 1) · B29 | 3 | +2.66 | +2.66 | +0.00 | 0 (0 / 0) | +2.41 → +2.41 |
| best (+5 / 1) · pooled | 35 | +3.73 | +3.70 | -1.07 | 1 (0 / 1) | +2.29 → +2.28 |
| +1 / 1 min (+1 / 1) · B25 | 8 | +4.92 | +3.65 | -10.14 | 2 (0 / 2) | +1.74 → +1.30 |
| +1 / 1 min (+1 / 1) · B26 | 5 | +3.99 | +2.97 | -5.15 | 1 (0 / 1) | +4.46 → +3.29 |
| +1 / 1 min (+1 / 1) · B28 | 19 | +3.32 | +2.52 | -15.27 | 5 (1 / 4) | +2.50 → +1.90 |
| +1 / 1 min (+1 / 1) · B29 | 3 | +2.66 | +0.97 | -5.08 | 1 (0 / 1) | +2.41 → +0.88 |
| +1 / 1 min (+1 / 1) · pooled | 35 | +3.73 | +2.71 | -35.63 | 9 (1 / 8) | +2.29 → +1.67 |

LOO best: Δ -1.07 pts · without the biggest (UAIUSDT 11-05 -1.07, 100% of Δ): +0.00 pts ⚠ one fill carries ≥ 50 % of the result · LOO +1 / 1 min: Δ -35.63 pts · without the biggest (INITUSDT 11-12 -5.15, 14% of Δ): -30.49 pts

### c · Backtest cross-check — HT 2025–26 (ht_bt_btc, MARKET_CRASH applied), 336 fills, today avg -0.10; avg Δ per fill over EVERY fill (fires)

| X \ T | 2 min | 5 min | 15 min | 60 min |
|---|---|---|---|---|
| +1 | -0.163 (92) | -0.253 (142) | -0.229 (207) | -0.142 (245) |
| +2 | -0.028 (42) | -0.010 (81) | -0.108 (140) | -0.116 (192) |
| +3 | +0.009 (22) | +0.040 (51) | +0.013 (93) | -0.091 (155) |
| +4 | -0.014 (12) | +0.055 (35) | +0.118 (68) | -0.058 (129) |
| +5 | -0.025 (8) | -0.067 (21) | -0.041 (41) | -0.064 (101) |

- best real cell +5 / 2 min: avg Δ -0.025 / fill, day-bootstrap 90 % CI [-0.041, -0.013] · per half-year 2025-H1 +0.000 (0) · 2025-H2 -0.029 (2) · 2026-H1 +0.000 (0) · 2026-H2 -0.048 (6)
- operator cell read at T = 2 (bars) +1 / 2 min: avg Δ -0.163 / fill, day-bootstrap 90 % CI [-0.409, +0.082] · per half-year 2025-H1 +0.102 (13) · 2025-H2 -0.284 (22) · 2026-H1 -0.441 (21) · 2026-H2 -0.019 (36)
- best backtest cell +4 / 15 min: avg Δ +0.118 [-0.060, +0.303]

## WILLY

### a · Path decomposition (path_labels on the traded path; group on today's %) and speed — minutes to the first trade through +1 / +2 / +3 % (before the stop)

| group | N | Σ today % | acct % (one size) | +1 % reached (median min) | +2 % | +3 % | +1 ≤ 1 min | +1 ≤ 2 min | +2 ≤ 2 min | +1 ≤ 5 min |
|---|---|---|---|---|---|---|---|---|---|---|
| CAPTURED | 9 | +41.8 | +38.2 | 8 (3.0) | 5 (1.8) | 4 (4.9) | 2 | 3 | 3 | 6 |
| LEFT_ON_TABLE | 17 | +20.0 | +18.3 | 17 (1.9) | 15 (4.8) | 11 (6.8) | 6 | 9 | 2 | 14 |
| NEVER_WORKED | 1 | -4.0 | -3.7 | 0 (–) | 0 (–) | 0 (–) | 0 | 0 | 0 | 0 |
| STOPPED_RECOVERED | 1 | -2.3 | -2.1 | 0 (–) | 0 (–) | 0 (–) | 0 | 0 | 0 | 0 |

Entry-side loss -5.8 acct % vs exit-side (GAVE_BACK) +0.0 → **ENTRY first**. Median minutes to +1 %: winners 2.2 (25 / 26 reach it) vs losers – (0 / 2); +1 % within 1 min: winners 8 / 26 · losers 0 / 2.

### b · Rule grid on the real kept fills — variant A (brief) — X ABOVE the fill's own target: fires only on RUNNER rows still open (pooled; cell = fires · losers saved Σ (n) · winners cut Σ (n) · **Σ Δ pts**)

| X \ T | 1 min | 2 min | 5 min | 15 min |
|---|---|---|---|---|
| +1 | 0 | 0 | 0 | 0 |
| +1.5 | 0 | 0 | 1 · +0.0 (0) · +0.2 (1) · **+0.2** | 1 · +0.0 (0) · +0.2 (1) · **+0.2** |
| +2 | 0 | 0 | 1 · +0.0 (0) · +0.7 (1) · **+0.7** | 1 · +0.0 (0) · +0.7 (1) · **+0.7** |
| +3 | 0 | 0 | 0 | 1 · +0.0 (0) · +1.7 (1) · **+1.7** |
| +5 | 0 | 0 | 0 | 0 |

Best cell (picked in-sample): +3 within 15 min, Σ Δ +1.68 pts → after a 30–50 % in-sample haircut +0.84 … +1.18. Operator cell +1 within 1 min: Σ Δ +0.00

| block | N | today avg | rule avg | Σ Δ pts | fires (saved / cut) | DCR one size today → rule (%/day) |
|---|---|---|---|---|---|---|
| best (+3 / 15) · B19 | 3 | +1.40 | +1.40 | +0.00 | 0 (0 / 0) | +0.76 → +0.76 |
| best (+3 / 15) · B20 | 1 | +6.60 | +6.60 | +0.00 | 0 (0 / 0) | +6.03 → +6.03 |
| best (+3 / 15) · B22 | 5 | +1.38 | +1.38 | +0.00 | 0 (0 / 0) | +2.06 → +2.06 |
| best (+3 / 15) · B23 | 1 | +1.25 | +1.25 | +0.00 | 0 (0 / 0) | +0.23 → +0.23 |
| best (+3 / 15) · B24 | 1 | +7.42 | +7.42 | +0.00 | 0 (0 / 0) | +6.79 → +6.79 |
| best (+3 / 15) · B25 | 6 | +1.08 | +1.08 | +0.00 | 0 (0 / 0) | +0.30 → +0.30 |
| best (+3 / 15) · B26 | 4 | -0.00 | -0.00 | +0.00 | 0 (0 / 0) | -0.03 → -0.03 |
| best (+3 / 15) · B27 | 3 | -0.27 | +0.29 | +1.68 | 1 (0 / 1) | -0.26 → +0.25 |
| best (+3 / 15) · B28 | 4 | +5.85 | +5.85 | +0.00 | 0 (0 / 0) | +0.90 → +0.90 |
| best (+3 / 15) · pooled | 28 | +1.98 | +2.04 | +1.68 | 1 (0 / 1) | +0.77 → +0.79 |
| +1 / 1 min (+1 / 1) · B19 | 3 | +1.40 | +1.40 | +0.00 | 0 (0 / 0) | +0.76 → +0.76 |
| +1 / 1 min (+1 / 1) · B20 | 1 | +6.60 | +6.60 | +0.00 | 0 (0 / 0) | +6.03 → +6.03 |
| +1 / 1 min (+1 / 1) · B22 | 5 | +1.38 | +1.38 | +0.00 | 0 (0 / 0) | +2.06 → +2.06 |
| +1 / 1 min (+1 / 1) · B23 | 1 | +1.25 | +1.25 | +0.00 | 0 (0 / 0) | +0.23 → +0.23 |
| +1 / 1 min (+1 / 1) · B24 | 1 | +7.42 | +7.42 | +0.00 | 0 (0 / 0) | +6.79 → +6.79 |
| +1 / 1 min (+1 / 1) · B25 | 6 | +1.08 | +1.08 | +0.00 | 0 (0 / 0) | +0.30 → +0.30 |
| +1 / 1 min (+1 / 1) · B26 | 4 | -0.00 | -0.00 | +0.00 | 0 (0 / 0) | -0.03 → -0.03 |
| +1 / 1 min (+1 / 1) · B27 | 3 | -0.27 | -0.27 | +0.00 | 0 (0 / 0) | -0.26 → -0.26 |
| +1 / 1 min (+1 / 1) · B28 | 4 | +5.85 | +5.85 | +0.00 | 0 (0 / 0) | +0.90 → +0.90 |
| +1 / 1 min (+1 / 1) · pooled | 28 | +1.98 | +1.98 | +0.00 | 0 (0 / 0) | +0.77 → +0.77 |

LOO best: Δ +1.68 pts · without the biggest (BARDUSDT 11-16 +1.68, 100% of Δ): +0.00 pts ⚠ one fill carries ≥ 50 % of the result · LOO +1 / 1 min: Δ +0.00 pts (no changed fill)

### c · Backtest cross-check — WILLY 2025–26 (today_keep), 514 fills, today avg -0.01; avg Δ per fill over EVERY fill (fires)

| X \ T | 2 min | 5 min | 15 min |
|---|---|---|---|
| +1 | +0.000 (0) | +0.000 (0) | +0.000 (0) |
| +1.5 | -0.089 (17) | -0.117 (27) | -0.163 (35) |
| +2 | -0.028 (15) | -0.136 (24) | -0.192 (33) |
| +3 | -0.050 (11) | -0.130 (20) | -0.178 (33) |
| +5 | +0.024 (3) | -0.037 (8) | -0.119 (19) |

- best real cell +3 / 15 min: avg Δ -0.178 / fill, day-bootstrap 90 % CI [-0.383, -0.014] · per half-year 2025-H1 -0.088 (8) · 2025-H2 +0.048 (8) · 2026-H1 -0.067 (6) · 2026-H2 -0.684 (11)
- operator cell read at T = 2 (bars) +1 / 2 min: avg Δ +0.000 / fill, day-bootstrap 90 % CI [+0.000, +0.000] · per half-year 2025-H1 +0.000 (0) · 2025-H2 +0.000 (0) · 2026-H1 +0.000 (0) · 2026-H2 +0.000 (0)
- best backtest cell +5 / 2 min: avg Δ +0.024 [+0.000, +0.049]

### b · Rule grid on the real kept fills — variant B — X BELOW the fill's own target: a speed-conditional lower take (pooled; cell = fires · losers saved Σ (n) · winners cut Σ (n) · **Σ Δ pts**)

| X \ T | 1 min | 2 min | 5 min | 15 min |
|---|---|---|---|---|
| +1 | 8 · +0.0 (0) · -28.6 (8) · **-28.6** | 12 · +0.0 (0) · -29.9 (12) · **-29.9** | 20 · +0.0 (0) · -40.7 (20) · **-40.7** | 20 · +0.0 (0) · -40.7 (20) · **-40.7** |
| +1.5 | 2 · +0.0 (0) · -25.3 (2) · **-25.3** | 2 · +0.0 (0) · -25.3 (2) · **-25.3** | 2 · +0.0 (0) · -25.3 (2) · **-25.3** | 2 · +0.0 (0) · -25.3 (2) · **-25.3** |
| +2 | 2 · +0.0 (0) · -24.3 (2) · **-24.3** | 2 · +0.0 (0) · -24.3 (2) · **-24.3** | 2 · +0.0 (0) · -24.3 (2) · **-24.3** | 2 · +0.0 (0) · -24.3 (2) · **-24.3** |
| +3 | 1 · +0.0 (0) · -17.8 (1) · **-17.8** | 1 · +0.0 (0) · -17.8 (1) · **-17.8** | 1 · +0.0 (0) · -17.8 (1) · **-17.8** | 2 · +0.0 (0) · -22.3 (2) · **-22.3** |
| +5 | 1 · +0.0 (0) · -15.8 (1) · **-15.8** | 1 · +0.0 (0) · -15.8 (1) · **-15.8** | 1 · +0.0 (0) · -15.8 (1) · **-15.8** | 1 · +0.0 (0) · -15.8 (1) · **-15.8** |

Best cell (picked in-sample): +5 within 1 min, Σ Δ -15.79 pts → after a 30–50 % in-sample haircut -7.89 … -11.05. Operator cell +1 within 1 min: Σ Δ -28.58

| block | N | today avg | rule avg | Σ Δ pts | fires (saved / cut) | DCR one size today → rule (%/day) |
|---|---|---|---|---|---|---|
| best (+5 / 1) · B19 | 3 | +1.40 | +1.40 | +0.00 | 0 (0 / 0) | +0.76 → +0.76 |
| best (+5 / 1) · B20 | 1 | +6.60 | +6.60 | +0.00 | 0 (0 / 0) | +6.03 → +6.03 |
| best (+5 / 1) · B22 | 5 | +1.38 | +1.38 | +0.00 | 0 (0 / 0) | +2.06 → +2.06 |
| best (+5 / 1) · B23 | 1 | +1.25 | +1.25 | +0.00 | 0 (0 / 0) | +0.23 → +0.23 |
| best (+5 / 1) · B24 | 1 | +7.42 | +7.42 | +0.00 | 0 (0 / 0) | +6.79 → +6.79 |
| best (+5 / 1) · B25 | 6 | +1.08 | +1.08 | +0.00 | 0 (0 / 0) | +0.30 → +0.30 |
| best (+5 / 1) · B26 | 4 | -0.00 | -0.00 | +0.00 | 0 (0 / 0) | -0.03 → -0.03 |
| best (+5 / 1) · B27 | 3 | -0.27 | -0.27 | +0.00 | 0 (0 / 0) | -0.26 → -0.26 |
| best (+5 / 1) · B28 | 4 | +5.85 | +1.91 | -15.79 | 1 (0 / 1) | +0.90 → +0.31 |
| best (+5 / 1) · pooled | 28 | +1.98 | +1.42 | -15.79 | 1 (0 / 1) | +0.77 → +0.56 |
| +1 / 1 min (+1 / 1) · B19 | 3 | +1.40 | +1.40 | +0.00 | 0 (0 / 0) | +0.76 → +0.76 |
| +1 / 1 min (+1 / 1) · B20 | 1 | +6.60 | +6.60 | +0.00 | 0 (0 / 0) | +6.03 → +6.03 |
| +1 / 1 min (+1 / 1) · B22 | 5 | +1.38 | +1.16 | -1.08 | 3 (0 / 3) | +2.06 → +1.74 |
| +1 / 1 min (+1 / 1) · B23 | 1 | +1.25 | +1.25 | +0.00 | 0 (0 / 0) | +0.23 → +0.23 |
| +1 / 1 min (+1 / 1) · B24 | 1 | +7.42 | +0.93 | -6.49 | 1 (0 / 1) | +6.79 → +0.85 |
| +1 / 1 min (+1 / 1) · B25 | 6 | +1.08 | +0.98 | -0.64 | 2 (0 / 2) | +0.30 → +0.27 |
| +1 / 1 min (+1 / 1) · B26 | 4 | -0.00 | -0.15 | -0.58 | 1 (0 / 1) | -0.03 → -0.16 |
| +1 / 1 min (+1 / 1) · B27 | 3 | -0.27 | -0.27 | +0.00 | 0 (0 / 0) | -0.26 → -0.26 |
| +1 / 1 min (+1 / 1) · B28 | 4 | +5.85 | +0.91 | -19.79 | 1 (0 / 1) | +0.90 → +0.15 |
| +1 / 1 min (+1 / 1) · pooled | 28 | +1.98 | +0.96 | -28.58 | 8 (0 / 8) | +0.77 → +0.38 |

LOO best: Δ -15.79 pts · without the biggest (IOTXUSDT 12-09 -15.79, 100% of Δ): +0.00 pts ⚠ one fill carries ≥ 50 % of the result · LOO +1 / 1 min: Δ -28.58 pts · without the biggest (IOTXUSDT 12-09 -19.79, 69% of Δ): -8.80 pts ⚠ one fill carries ≥ 50 % of the result

### c · Backtest cross-check — WILLY 2025–26 (today_keep), 514 fills, today avg -0.01; avg Δ per fill over EVERY fill (fires)

| X \ T | 2 min | 5 min | 15 min |
|---|---|---|---|
| +1 | -0.205 (203) | -0.175 (274) | -0.176 (352) |
| +1.5 | -0.042 (69) | -0.050 (98) | -0.029 (120) |
| +2 | -0.055 (42) | -0.076 (66) | -0.060 (83) |
| +3 | -0.000 (13) | +0.006 (29) | +0.011 (41) |
| +5 | +0.030 (5) | +0.057 (9) | +0.066 (15) |

- best real cell +5 / 2 min: avg Δ +0.030 / fill, day-bootstrap 90 % CI [+0.000, +0.068] · per half-year 2025-H1 +0.000 (0) · 2025-H2 +0.068 (4) · 2026-H1 +0.000 (0) · 2026-H2 +0.041 (1)
- operator cell read at T = 2 (bars) +1 / 2 min: avg Δ -0.205 / fill, day-bootstrap 90 % CI [-0.410, -0.013] · per half-year 2025-H1 -0.084 (29) · 2025-H2 +0.039 (67) · 2026-H1 -0.183 (59) · 2026-H2 -0.643 (48)
- best backtest cell +5 / 15 min: avg Δ +0.066 [+0.012, +0.128]

## Verdict (two-sided rule: a quick take must save more losers than it cuts winners, survive leave-one-out and the in-sample haircut, and not be refuted by the backtest)

- **WILLY_HT — refuted, no observe line.** Speed points the WRONG way for a quick take: winners hit +1 % fast (median 1.8 min) and the GAVE_BACK losers slowly (median 8.2 min) — the fast movers are the +6 TP winners. Operator cell +1 within 1 min: Σ Δ -35.6 pts (9 fires, 1 loser saved vs the rest winners cut). Every one of the 25 cells is ≤ 0; the 'best' (+5 / 1 min, -1.07) is a single cut winner. HT's loss sits on the exit side (GAVE_BACK) but those trades turn LATE, so a speed-gated take cannot reach them. Backtest (T ≥ 2): the +1 / +2 rows lose in every T; the best bar cell (+4 / 15 min, +0.118 / fill, 90 % CI [-0.060, +0.303]) crosses 0 and the same cell on the real fills is a pure winner cut — master over backtest.
- **WILLY variant A (brief: X above the fill's own target)** — fires only on RUNNER rows still open past their target: 1 fill in 28 (BARD 11-16, +1.68 pts on +3 within 15 min — an IMPROVED winner, the 'cut' column here is positive), LOO → 0. Backtest the same cell -0.178 / fill (CI [-0.383, -0.014], 2026-H2 strongly negative): locking a runner at +X early chops the runner that DL 541 exists to keep. **Nothing.**
- **WILLY variant B (X below the target — where the operator's '+1 % within 1 min' lives; every WILLY target is ≥ +1.25)** — every cell negative; +1 within 1 min: Σ Δ -28.6 pts, 8 fires, 0 losers saved (WILLY's 2 kept losers never reached +1 %), 8 winners cut (IOTX 12-09 +20.7 runner → +0.93 alone −19.8). Backtest +1 / 2 min -0.205 / fill (CI [-0.410, -0.013]). WILLY's loss is on the ENTRY side (NEVER_WORKED / STOPPED_RECOVERED, 0 GAVE_BACK) — no exit can fix it. The only positive backtest cells (+5 within 2–15 min, ≤ 15 fires in 2 years) have 1 real fire and it LOSES -15.8 pts. **Nothing.**
- **Ship / observe / nothing: NOTHING on either sleeve** (no cell clears the two-sided rule; no observe line — unlike FB / DIST, there is no pocket of fast give-back losers to protect). Same mechanism as the EXH null: a quick take on a sleeve whose winners are its fast movers collects +1–2 % on the trades that would have run to the TP. Re-open trigger: GAVE_BACK HT losers that reach +2 % within 2 min (today 0 of 6).

Caveats: master HT rows are re-walked (TP 6), so their bound is the stop only; 3 B28 HT rows are ADMITTED refusals (modelled entry, +6 upper bound); pre-DL 541 WILLY master rows have no runner stamp (treated as non-runner); the WILLY backtest entry = the entry-minute 1m open.
