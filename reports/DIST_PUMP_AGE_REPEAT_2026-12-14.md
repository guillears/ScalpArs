# DIST — pump age at entry + first vs repeat on the same pump (2026-12-14)

Research only, no bot change. Pre-registration: `reports/DIST_PUMP_AGE_REPEAT_2026-12-14_PREREG.md`. Script: `scripts/DIST_PUMP_AGE_REPEAT_2026-12-14.py`.

Backtest kept on today's stack: 1493 · 43% · +0.98 · breakeven WR 35.6% · coverage: age 100.0%, attempt 100.0%

Real batch kept: 21 · 38% · +0.37 · age coverage 100% · spike stamp coverage 100%

## H1 pump age — predicted worse side: > 24 h

| bucket | backtest ALL | DESIGN < 2025-07 | HOLDOUT | batch (real) |
|---|---|---|---|---|
| < 6 h | 1085 · 42% · +0.88 | 452 · 42% · +1.02 | 633 · 42% · +0.78 | 17 · 35% · -0.14 |
| 6–24 h | 197 · 45% · +1.02 | 45 · 49% · +1.54 | 152 · 43% · +0.87 | 3 · 67% · +4.73 |
| > 24 h | 211 · 45% · +1.42 | 56 · 41% · +0.99 | 155 · 47% · +1.57 | 1 · 0% · -3.96 |

Zone > 24 h: 211 · 45% · +1.42 vs rest 1282 · 42% · +0.90 · zone mean 97.5 % CI +0.26 … +2.62 · zone − rest -0.70 … +1.80 · Δ DESIGN -0.07 / HOLDOUT +0.77 · days 174 · largest day 3% / pair 4% of the zone loss

Half-years (zone vs rest): 2023-H2 6 · 83% · +6.95 vs +2.49 · 2024-H1 10 · 40% · +0.90 vs +0.58 · 2024-H2 21 · 29% · -0.31 vs +0.86 · 2025-H1 19 · 42% · +0.61 vs +0.81 · 2025-H2 73 · 44% · +1.05 vs +0.63 · 2026-H1 40 · 52% · +2.39 vs +0.42 · 2026-H2 42 · 48% · +1.70 vs +1.60

Pass legs: ① WR < breakeven ✗ · ② zone avg < 0 (97.5 % day CI) ✗ · ③ ≥ 8 days, no day / pair ≥ 50 % of loss ✓ · ④ N ≥ 15 ✓ · same sign DESIGN / HOLDOUT (zone worse) ✗ · worse in ≥ 2/3 of half-years (2 / 6) ✗

**FAIL**

| set | before N · WR · avg | total % | DCR %/day | max DD | after (zone blocked) N · WR · avg | total % | DCR | max DD |
|---|---|---|---|---|---|---|---|---|
| backtest | 1493 · 43% · +0.98 | +1457 | +0.597 | -56.9 | 1282 · 42% · +0.90 | +1158 | +0.466 | -56.2 |
| batch (real) | 21 · 38% · +0.37 | +7.8 | +0.098 | -17.1 | 20 · 40% · +0.59 | +11.8 | +0.189 | -15.0 |

Sensitivity > 12 h: zone 313 · 45% · +1.35 vs rest 1180 · 42% · +0.88

Sensitivity > 48 h: zone 101 · 49% · +1.82 vs rest 1392 · 42% · +0.91

## H2 first vs repeat — predicted worse side: attempt ≥ 2

| bucket | backtest ALL | DESIGN < 2025-07 | HOLDOUT | batch (real) |
|---|---|---|---|---|
| first | 1261 · 42% · +0.90 | 483 · 42% · +0.96 | 778 · 42% · +0.86 | 20 · 35% · -0.10 |
| repeat ≥ 2 | 232 · 46% · +1.39 | 70 · 46% · +1.73 | 162 · 46% · +1.24 | 1 · 100% · +9.88 |

Zone attempt ≥ 2: 232 · 46% · +1.39 vs rest 1261 · 42% · +0.90 · zone mean 97.5 % CI +0.26 … +2.48 · zone − rest -0.71 … +1.66 · Δ DESIGN +0.77 / HOLDOUT +0.38 · days 189 · largest day 3% / pair 3% of the zone loss

Half-years (zone vs rest): 2023-H2 8 · 88% · +7.82 vs +2.31 · 2024-H1 16 · 44% · +0.91 vs +0.56 · 2024-H2 20 · 35% · +0.76 vs +0.68 · 2025-H1 26 · 42% · +1.10 vs +0.74 · 2025-H2 82 · 49% · +1.68 vs +0.48 · 2026-H1 45 · 40% · +0.12 vs +0.82 · 2026-H2 35 · 49% · +1.65 vs +1.61

Pass legs: ① WR < breakeven ✗ · ② zone avg < 0 (97.5 % day CI) ✗ · ③ ≥ 8 days, no day / pair ≥ 50 % of loss ✓ · ④ N ≥ 15 ✓ · same sign DESIGN / HOLDOUT (zone worse) ✗ · worse in ≥ 2/3 of half-years (1 / 6) ✗

**FAIL**

| set | before N · WR · avg | total % | DCR %/day | max DD | after (zone blocked) N · WR · avg | total % | DCR | max DD |
|---|---|---|---|---|---|---|---|---|
| backtest | 1493 · 43% · +0.98 | +1457 | +0.597 | -56.9 | 1261 · 42% · +0.90 | +1135 | +0.460 | -66.5 |
| batch (real) | 21 · 38% · +0.37 | +7.8 | +0.098 | -17.1 | 20 · 35% · -0.10 | -2.0 | -0.113 | -17.1 |

