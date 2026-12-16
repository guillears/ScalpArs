# DIST — red candle in the coin's own ATR (2026-12-16)

Pre-registered: reports/DIST_CANDLE_ATR_2026-12-16_PREREG.md. z = candle % ÷ 15m ATR % (both at the signal candle).

Backtest 1,493 today's-stack DIST fills · z median 1.01 · share LOW / MID / HIGH 49 % / 32 % / 18 %

## ① z buckets (backtest, net %, Exit B with live costs)

| bucket | N | WR | avg % | Σ % | stopped | stopped ≤ 2 h |
|---|---|---|---|---|---|---|
| LOW (z < 1) | 736 | 40 % | +0.69 | +508 | 60 % | 50 % |
| MID (z 1–2) | 482 | 44 % | +1.11 | +533 | 55 % | 41 % |
| HIGH (z ≥ 2) | 275 | 48 % | +1.51 | +416 | 51 % | 35 % |
| all | 1493 | 43 % | +0.98 | +1457 | 57 % | 44 % |

DESIGN / HOLDOUT avg % per bucket: LOW +0.86 / +0.59 (277 / 459) · MID +1.57 / +0.78 (199 / 283) · HIGH +0.45 / +1.93 (77 / 198)

Half-years (avg % · N), LOW / MID / HIGH:

- 2023-H2: LOW +2.67 (49) · MID +4.22 (31) · HIGH +0.11 (15)
- 2024-H1: LOW +0.66 (72) · MID +0.62 (49) · HIGH +0.36 (20)
- 2024-H2: LOW +0.56 (71) · MID +1.01 (55) · HIGH +0.19 (16)
- 2025-H1: LOW +0.24 (85) · MID +1.49 (64) · HIGH +0.87 (26)
- 2025-H2: LOW +0.84 (209) · MID +0.32 (134) · HIGH +0.95 (95)
- 2026-H1: LOW -0.11 (135) · MID +0.54 (77) · HIGH +2.75 (60)
- 2026-H2: LOW +0.95 (115) · MID +1.89 (72) · HIGH +2.96 (43)

## ② Dose-response: z quintiles (descriptive)

| quintile (z range) | N | WR | avg % | Σ % | stopped | stopped ≤ 2 h |
|---|---|---|---|---|---|---|
| Q1 (0.00 … 0.42) | 299 | 39 % | +0.48 | +144 | 61 % | 52 % |
| Q2 (0.42 … 0.79) | 298 | 42 % | +0.87 | +258 | 58 % | 49 % |
| Q3 (0.80 … 1.28) | 299 | 40 % | +0.72 | +216 | 60 % | 45 % |
| Q4 (1.28 … 1.93) | 298 | 46 % | +1.32 | +394 | 53 % | 40 % |
| Q5 (1.93 … 4.45) | 299 | 47 % | +1.49 | +445 | 52 % | 35 % |

## ③ Primary reads (HOLDOUT ≥ 2025-07-01) + luck test

N1: HIGH − LOW = +1.34 %/fill, day-block 95 % CI +0.06 … +2.59

| test | N (good / bad side) | good side avg | bad side avg | Δ | DESIGN Δ | t |
|---|---|---|---|---|---|---|
| N1 HIGH − LOW | 198 / 459 | +1.93 | +0.59 | +1.34 | -0.41 | +2.12 |
| N2 VERY BIG: z ≥ 1.5 − z < 1.5 | 220 / 25 | +1.84 | +2.09 | -0.25 | -8.70 | -0.14 |
| N2 BIG: z ≥ 1.5 − z < 1.5 | 98 / 185 | +1.13 | +0.99 | +0.14 | -0.79 | +0.16 |
| N2 SMALL: z ≥ 1.5 − z < 1.5 | 5 / 407 | -2.85 | +0.33 | -3.18 | -2.35 | -8.77 |

Luck test: max observed t +2.12 vs the shuffled 95th percentile +2.42 → FAIL (family of 4, one-sided).

Converse read (descriptive): inside each z bucket, avg % by the plain % bucket (VERY BIG / BIG / SMALL, N):

- LOW: VERY BIG +9.83 (2) · BIG +1.44 (93) · SMALL +0.55 (641)
- MID: VERY BIG +1.33 (90) · BIG +1.00 (287) · SMALL +1.20 (105)
- HIGH: VERY BIG +2.01 (202) · BIG +0.20 (71) · SMALL -2.08 (2)

## ④ Locked EXPECTANCY bar on the LOW-z cell (block candidate)

N 736 · WR 40 % vs breakeven 35.6 % → ✗ · mean +0.69, day-block CI +0.16 … +1.19, P(mean < 0) 0.01 → ✗ · 485 days · top pair 2 % / top day 1 % of the loss

## ⑤ Before → after (one size X 0.609; DCR %/day over every calendar day · max DD · worst day)

| set | today | block LOW z | HIGH z × 1.5 | VERY BIG × 1.5 (DL 748) |
|---|---|---|---|---|
| backtest full | +0.604 · -58.8 · -21.8 | +0.402 · -52.0 · -18.8 | +0.677 · -62.0 · -24.9 | +0.702 · -62.4 · -26.9 |
| DESIGN | +0.421 · -34.5 · -19.2 | +0.252 · -31.9 · -15.4 | +0.424 · -40.0 · -24.9 | +0.445 · -36.6 · -26.9 |
| HOLDOUT | +0.868 · -58.8 · -21.8 | +0.619 · -52.0 · -18.8 | +1.044 · -62.0 · -23.7 | +1.073 · -62.4 · -25.7 |

At the SAME max DD as today (-58.8 %, close-day path; whole DIST size rescaled): HIGH z × 1.5 +0.640 %/day (size × 0.93) vs VERY BIG × 1.5 +0.660 %/day (size × 0.93) vs today +0.604.

## ⑥ Real DIST fills (as traded, in-sample; scalpars_orders_paper_2026-12-16_12-36-24.csv)

| bucket | N | WR | avg % | Σ % |
|---|---|---|---|---|
| LOW | 16 | 31 % | -0.85 | -13.7 |
| MID | 7 | 57 % | +3.57 | +25.0 |
| HIGH | 5 | 20 % | -2.48 | -12.4 |
| all | 28 | 36 % | -0.04 | -1.1 |

VTHO 12-16: z 0.53 (LOW).
Batch block LOW z: DCR -0.125 → +0.230 %/day · max DD -17.9 → -12.3 · worst day -9.0 → -3.8
Batch HIGH z × 1.5: DCR -0.125 → -0.281 %/day · max DD -17.9 → -21.4 · worst day -9.0 → -9.5
Batch VERY BIG × 1.5: DCR -0.125 → -0.011 %/day · max DD -17.9 → -19.9 · worst day -9.0 → -9.5

## Verdict

- N1 FAIL: luck test (above) and DESIGN reversed (HIGH − LOW DESIGN -0.41 vs HOLDOUT +1.34).
- N2 FAIL: z does not sort inside the VERY BIG / BIG buckets; the SMALL z ≥ 1.5 cell has 5 fills (degenerate t).
- N3 (descriptive): low z is stopped faster (≤ 2 h 50 % vs 35 %) but still nets positive — not a filter.
- Block LOW z: fails the locked EXPECTANCY bar (WR 40 % > 35.6 %, mean +0.69 > 0).
- HIGH z tilt: Pattern-W gate fails on WR (48 % < 70 %); weaker than the DL 748 VERY BIG tilt at equal drawdown.
- → NO CHANGE, no observe line.
