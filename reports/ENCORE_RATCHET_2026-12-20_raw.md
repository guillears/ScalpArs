# ENCORE RATCHET on today's exit — raw output (PREREG: ENCORE_RATCHET_2026-12-20_PREREG.md)

rows walked 710 · parity TODAY vs exit-search TODAY max |Δ| 0.0000 · vs enc_walk FADE 0.0000 (gate < 0.0001)
live-rule rows 164 → crash-guard removes 7 (blocked list 7 unique entries) → 157

## Each cell on its OWN one-per-coin set (0.75 × 5× one size, X = 0.914)
| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|---|
| TODAY | 2025-26 | 106 | 37% | +12.27 | +6.88 | +0.986 | -53.5 | -18.5 |
| TODAY | 2021-24 | 45 | 51% | +6.69 | +3.03 | +0.199 | -37.6 | -9.4 |
| RATCHET | 2025-26 | 107 | 36% | +12.39 | +7.05 | +1.007 | -53.0 | -18.5 |
| RATCHET | 2021-24 | 45 | 51% | +6.37 | +3.05 | +0.191 | -32.3 | -9.2 |

## Paired Δ vs TODAY on today's set (winsorised ± 100)
| affected 25-26 / 21-24 | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best-3 Δ (25-26 / 21-24) | 2021–24 day-bootstrap P(Δ ≤ 0) | giants ≥ +30 kept 25-26 · 21-24 · pooled | Σ giants today → ratchet 25-26 · 21-24 |
|---|---|---|---|---|---|---|---|
| 49 / 29 | -0.15 | +0.98 | -0.32 | -0.15 / -0.59 | 0.754 | 17/18 · 6/6 · 96% | +1590 → +1601 · +289 → +274 |

DCR today → ratchet: 2025-26 +0.986 → +1.007 · 2021-24 +0.199 → +0.191 %/day

## Where it acts (affected rows on today's set): today's exit reason → Δ
| era | today exit | N affected | avg today | avg ratchet | Σ Δ |
|---|---|---|---|---|---|
| 2025-26 | end | 1 | +161.73 | +161.73 | +0.0 |
| 2025-26 | signal | 7 | +78.99 | +78.99 | +0.0 |
| 2025-26 | stop | 5 | -9.12 | -7.95 | +5.9 |
| 2025-26 | trail | 36 | +27.47 | +28.25 | +27.9 |
| 2021-24 | end | 1 | +10.45 | +10.45 | +0.0 |
| 2021-24 | signal | 3 | +44.77 | +44.77 | +0.0 |
| 2021-24 | stop | 3 | -10.15 | -8.02 | +6.4 |
| 2021-24 | trail | 22 | +11.46 | +10.51 | -20.8 |

## REAL ENCORE fills, re-walked on their own 1m paths at the real entry price (information only)
parity TODAY vs booked (Σ): +14.5 vs -30.2 · N 6
| cell | N | Σ | avg | WR | affected | Δ Σ vs TODAY |
|---|---|---|---|---|---|---|
| TODAY | 6 | +14.5 | +2.42 | 33% | 0 | +0.0 |
| RATCHET | 6 | +14.5 | +2.42 | 33% | 1 | +0.0 |
| pair | opened | booked | today walk | ratchet |
|---|---|---|---|---|
| RIVERUSDT | 2026-12-02T17:05 | +6.0 (ENCORE_TRAIL) | +50.5 (signal) | +50.5 (signal) |
| EVAAUSDT | 2026-12-03T21:05 | -9.7 (STOP_LOSS) | -10.1 (stop) | -10.1 (stop) |
| RIVERUSDT | 2026-12-04T10:40 | -10.7 (STOP_LOSS) | -10.1 (stop) | -10.1 (stop) |
| STRKUSDT | 2026-12-08T03:05 | -10.2 (STOP_LOSS) | -10.1 (stop) | -10.1 (stop) |
| INITUSDT | 2026-12-17T15:15 | +2.4 (ENCORE_TRAIL) | +2.5 (trail) | +2.5 (trail) |
| OUSDT | 2026-12-18T23:55 | -8.1 (STOP_LOSS) | -8.2 (stop) | -8.2 (stop) |

verdict (frozen rule): RATCHET FAIL
