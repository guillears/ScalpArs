# ENCORE buyers-fade arm +15 / +20 / +25 vs +30 — raw output (PREREG: ENCORE_FADE_ARM_2026-12-21_PREREG.md)

rows walked 710 · parity today's exit (cvd_div@30 on 5 × ATR) vs enc_walk FADE: max |Δ| 0.0000 (gate < 0.01)
live-rule rows 164 → crash guard removes 7 (blocked list 7 unique entries) → 157
today's one-per-coin set: 2025-26 106 · 2021-24 45

## Each cell on its OWN one-per-coin set (0.75 × 5× one size)
| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|---|
| F30 (today) | 2025-26 | 106 | 37% | +12.27 | +6.88 | +0.986 | -53.5 | -18.5 |
| F30 (today) | 2021-24 | 45 | 51% | +6.69 | +3.03 | +0.199 | -37.6 | -9.4 |
| F15 | 2025-26 | 106 | 38% | +12.07 | +6.67 | +0.970 | -53.5 | -18.5 |
| F15 | 2021-24 | 45 | 56% | +8.48 | +4.97 | +0.264 | -31.3 | -9.2 |
| F20 | 2025-26 | 106 | 37% | +11.93 | +6.53 | +0.948 | -53.5 | -18.5 |
| F20 | 2021-24 | 45 | 53% | +8.46 | +4.93 | +0.259 | -37.6 | -9.3 |
| F25 | 2025-26 | 106 | 37% | +12.20 | +6.81 | +0.978 | -53.5 | -18.5 |
| F25 | 2021-24 | 45 | 51% | +7.91 | +4.34 | +0.237 | -37.6 | -9.4 |

## Paired Δ vs today on today's trades (winsorised ± 100) — the frozen rule
| cell | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best 3 (25-26 / 21-24) | p raw | p studentised | changed trades (25-26 / 21-24) | Σ saved / Σ cut | giants cut (25-26 / 21-24) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| F15 | +0.14 | -0.69 | +1.79 | -0.45 / +0.15 | 0.069 | 0.054 | 6 / 8 | +128.9 / -69.6 | 0 / 0 | NO CHANGE |
| F20 | -0.10 | -0.69 | +1.77 | -0.44 / +0.32 | 0.073 | 0.015 | 5 / 6 | +89.7 / -46.7 | 0 / 0 | NO CHANGE |
| F25 | -0.13 | +0.00 | +1.22 | -0.12 / +0.15 | 0.181 | 0.026 | 2 / 5 | +61.7 / -14.6 | 0 / 0 | NO CHANGE |

## Paired Δ by ATR(1h) % at entry (terciles of today's set, both eras; information)
| ATR tercile | range % | N | F15 Δ avg (Σ) | F20 Δ avg (Σ) | F25 Δ avg (Σ) |
|---|---|---|---|---|---|
| low | 1.6–3.8 | 51 | +1.65 (+84.1) | +1.63 (+82.9) | +1.08 (+54.8) |
| mid | 3.9–5.3 | 50 | -0.90 (-45.0) | -0.90 (-45.0) | -0.26 (-12.9) |
| high | 5.3–38.5 | 50 | +0.40 (+20.2) | +0.10 (+5.0) | +0.10 (+5.1) |

## Today's trades by the best gain within 120 h (where the arms can differ; information)
| best reached | N | today avg | F15 avg | F20 avg | F25 avg |
|---|---|---|---|---|---|
| +15 … +20 | 14 | -3.50 | -3.50 | -3.50 | -3.50 |
| +20 … +25 | 8 | -9.01 | -2.53 | -5.34 | -9.01 |
| +25 … +30 | 13 | -0.74 | +2.09 | +2.09 | +2.18 |
| +30 … +60 | 33 | +5.89 | +5.75 | +6.40 | +6.40 |
| +60 … more | 44 | +42.99 | +42.43 | +42.08 | +42.81 |

verdict (frozen rule): F15 NO CHANGE · F20 NO CHANGE · F25 NO CHANGE
