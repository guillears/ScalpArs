# EXH lower TP + bigger size (2026-12-19)

Code: `scripts/EXH_TP_SIZE_2026-12-19.py`. TP = min(20 × ATR, cap); stop min(1.5 × ATR, 6 %); 24 h. Net % per fill, no funding in the walks. Prior: DL 603 / 609 / 728 / 732 / 752 (lower TP at today's size: worse). New: the same exits at HT size and at the largest size that keeps the worst day ≥ −20 %.

### Current batch on today's filters — 61 fills

| exit | WR | avg % | %/day @ today 0.61 | max DD | worst day | %/day @ HT 1.46 | max DD | worst day | largest size with worst day ≥ −20 % | %/day there | max DD there |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **today TP 7** | 56 % | +1.15 | +1.224 | -17.9 % | -10.2 % | +2.550 | -40.1 % | -24.4 % | 1.15 | +2.118 | -32.4 % |
| TP 6 | 61 % | +1.22 | +1.318 | -20.5 % | -10.2 % | +2.808 | -44.8 % | -24.4 % | 1.15 | +2.312 | -36.5 % |
| TP 5 | 64 % | +1.03 | +1.128 | -14.6 % | -7.6 % | +2.477 | -32.6 % | -18.1 % | 1.60 | +2.668 | -35.3 % |
| TP 4 | 69 % | +0.90 | +1.001 | -8.8 % | -7.7 % | +2.244 | -20.9 % | -18.4 % | 1.55 | +2.360 | -22.1 % |

Backtest parity: TP 7 walk vs w7 max |gap| 0.000

### Backtest (today's stack, 1m) — 1649 fills

| exit | WR | avg % | %/day @ today 0.61 | max DD | worst day | %/day @ HT 1.46 | max DD | worst day | largest size with worst day ≥ −20 % | %/day there | max DD there |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **today TP 7** | 52 % | +1.20 | +1.205 | -42.3 % | -23.3 % | +2.437 | -78.7 % | -55.9 % | 0.50 | +1.009 | -35.9 % |
| TP 6 | 55 % | +1.07 | +1.082 | -40.1 % | -24.5 % | +2.211 | -75.0 % | -58.8 % | 0.45 | +0.821 | -31.0 % |
| TP 5 | 59 % | +0.89 | +0.909 | -31.0 % | -18.1 % | +1.896 | -64.2 % | -43.4 % | 0.65 | +0.963 | -32.8 % |
| TP 4 | 63 % | +0.71 | +0.728 | -33.0 % | -17.0 % | +1.535 | -68.4 % | -40.8 % | 0.70 | +0.825 | -37.3 % |

Per half-year avg % / fill: 2024-H1: +1.91 / +1.44 / +1.48 / +0.89 · 2024-H2: +1.39 / +1.19 / +1.04 / +0.71 · 2025-H1: +0.60 / +0.72 / +0.56 / +0.44 · 2025-H2: +1.07 / +0.92 / +0.79 / +0.70 · 2026-H1: +1.35 / +1.12 / +0.82 / +0.68 · 2026-H2: +1.40 / +1.29 / +1.09 / +0.86  (TP 7 / 6 / 5 / 4)

