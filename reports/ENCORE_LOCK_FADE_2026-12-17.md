# ENCORE — earlier profit lock + buyers-fade arm level (pre-registered: ENCORE_LOCK_FADE_2026-12-17_PREREG.md)

```
rows walked 710 · parity today's exit (cvd_div@30 on 5 × ATR) vs enc_walk FADE: max |Δ| 0.0000 (gate < 0.01)
live-rule rows (R ≥ 1, CHURN skip): 164 · today's one-per-coin set: 2025-26 109 · 2021-24 49

## Today's exit (reference)
  2025-26: N 109 · WR 36% · avg +11.65 · w/o best 3 +6.40 · %/day +0.746 · max DD -39.4 · worst day -12.3 · losing streak 10 · giants (≥ +100) 5
  2021-24: N 49 · WR 51% · avg +6.78 · w/o best 3 +3.45 · %/day +0.160 · max DD -26.7 · worst day -11.1 · losing streak 7 · giants (≥ +100) 0

## Cells — paired Δ vs today on today's trades (winsorised ± 100)
| cell | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best 3 (DEV / OOS) | OOS p (max-null) | WR today → cell (DEV) | giants cut (DEV / OOS) | verdict |
|---|---|---|---|---|---|---|---|---|
| F10 | +0.24 | -1.94 | +1.33 | -1.30 / -0.05 | 0.527 | 36% → 39% | 1 / 0 | fail |
| F15 | +0.14 | -0.64 | +1.65 | -0.44 / +0.14 | 0.441 | 36% → 37% | 0 / 0 | fail |
| F20 | -0.10 | -0.64 | +1.62 | -0.42 / +0.29 | 0.448 | 36% → 36% | 0 / 0 | fail |
| L3/-3 | -2.18 | -0.76 | -1.74 | -1.82 / -2.32 | 1.000 | 36% → 26% | 1 / 0 | fail |
| L3/0 | -3.89 | -8.14 | -5.38 | -6.17 / -6.39 | 1.000 | 36% → 38% | 4 / 0 | fail |
| L5/-3 | -1.33 | -1.17 | -1.73 | -1.50 / -2.31 | 1.000 | 36% → 27% | 1 / 0 | fail |
| L5/0 | -0.55 | -4.41 | -3.82 | -2.57 / -4.73 | 1.000 | 36% → 44% | 2 / 0 | fail |
| L7/-3 | +0.45 | -0.17 | -1.93 | -0.01 / -2.51 | 1.000 | 36% → 30% | 0 / 0 | fail |
| L7/0 | +0.86 | -3.65 | -2.92 | -1.40 / -3.76 | 1.000 | 36% → 43% | 1 / 0 | fail |

## Risk view (each cell's own one-position-per-coin set, 0.5 × 5×; information)
| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day | losing streak |
|---|---|---|---|---|---|---|---|---|---|
| F30 (today) | 2025-26 | 109 | 36% | +11.65 | +6.40 | +0.746 | -39.4 | -12.3 | 10 |
| F30 (today) | 2021-24 | 49 | 51% | +6.78 | +3.45 | +0.160 | -26.7 | -11.1 | 7 |
| F10 | 2025-26 | 109 | 39% | +10.41 | +5.32 | +0.681 | -51.0 | -12.3 | 9 |
| F10 | 2021-24 | 49 | 55% | +8.11 | +4.88 | +0.196 | -21.9 | -7.7 | 6 |
| F15 | 2025-26 | 109 | 37% | +11.45 | +6.19 | +0.733 | -39.4 | -12.3 | 9 |
| F15 | 2021-24 | 49 | 55% | +8.43 | +5.22 | +0.205 | -21.9 | -11.1 | 6 |
| F20 | 2025-26 | 109 | 36% | +11.31 | +6.05 | +0.719 | -39.4 | -12.3 | 10 |
| F20 | 2021-24 | 49 | 53% | +8.41 | +5.18 | +0.202 | -26.7 | -11.1 | 7 |
| L3/-3 | 2025-26 | 111 | 26% | +10.03 | +4.83 | +0.695 | -29.7 | -8.0 | 10 |
| L3/-3 | 2021-24 | 49 | 39% | +5.04 | +2.13 | +0.122 | -15.3 | -8.6 | 7 |
| L3/0 | 2025-26 | 114 | 39% | +3.20 | +0.60 | +0.245 | -22.8 | -6.2 | 11 |
| L3/0 | 2021-24 | 49 | 33% | +1.41 | -0.33 | +0.034 | -10.1 | -6.2 | 5 |
| L5/-3 | 2025-26 | 111 | 27% | +10.33 | +5.13 | +0.719 | -27.2 | -12.3 | 10 |
| L5/-3 | 2021-24 | 49 | 41% | +5.05 | +2.14 | +0.122 | -15.3 | -8.5 | 7 |
| L5/0 | 2025-26 | 111 | 45% | +10.23 | +5.06 | +0.734 | -21.2 | -12.3 | 9 |
| L5/0 | 2021-24 | 49 | 41% | +2.97 | +0.37 | +0.072 | -11.9 | -6.2 | 4 |
| L7/-3 | 2025-26 | 110 | 30% | +11.70 | +6.50 | +0.806 | -30.3 | -12.3 | 10 |
| L7/-3 | 2021-24 | 49 | 43% | +4.86 | +1.93 | +0.116 | -19.0 | -12.8 | 7 |
| L7/0 | 2025-26 | 110 | 44% | +11.26 | +6.07 | +0.787 | -26.0 | -12.3 | 5 |
| L7/0 | 2021-24 | 49 | 53% | +3.87 | +1.13 | +0.094 | -15.8 | -11.0 | 3 |
```

## Addendum (deep review, before commit — no verdict change)
- OOS p as reported = raw-mean max-null over the 9 cells (lock cells have 2–3 × the spread and dominate it). Studentised max-null: F10 0.31 · F15 0.19 · F20 0.079 (per-cell 0.10 / 0.058 / 0.037). F20 still fails: 2025 −0.10 · 2026 −0.64 · DEV without best 3 −0.42.
- Paired Δ uses today's one-position-per-coin set; each cell's own set gives the same signs (e.g. F10 2026 −3.20, L7/−3 2025 +0.45 · 2026 −0.62 · OOS −1.93).
- L7/−3 is positive in 2025 (+0.45) — 'negative everywhere' does not hold for it; it fails on 2026 and 2021–24.
- The lower fade arms help 2021–24 consistently and fail on 2026 → mixed across eras, not shown to be noise.
- Rows with unknown R (195) dropped (ENCORE_CRASH / TRAIL convention); the registered real-fill view was not computed (4 closed real fills).
