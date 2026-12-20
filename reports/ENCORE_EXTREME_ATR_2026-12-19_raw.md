# ENCORE extreme ATR(1h) at entry — raw output (PREREG: ENCORE_EXTREME_ATR_2026-12-19_PREREG.md)

## ① CURRENT BATCH — real ENCORE_LONG fills, ATR(1h) at entry
| pair | opened | status | booked % | exit | peak % | ATR(1h) at entry % |
|---|---|---|---|---|---|---|
| RIVERUSDT | 2026-12-02T17:05 | CLOSED | +6.01 | ENCORE_TRAIL | +62.30 | 5.76 |
| EVAAUSDT | 2026-12-03T21:05 | CLOSED | -9.66 | STOP_LOSS | +6.87 | 16.10 |
| RIVERUSDT | 2026-12-04T10:40 | CLOSED | -10.71 | STOP_LOSS | +6.48 | 5.78 |
| STRKUSDT | 2026-12-08T03:05 | CLOSED | -10.15 | STOP_LOSS | +1.99 | 5.94 |
| INITUSDT | 2026-12-17T15:15 | CLOSED | +2.41 | ENCORE_TRAIL | +24.80 | 6.70 |
| OUSDT | 2026-12-18T23:55 | CLOSED | -8.11 | STOP_LOSS | +1.24 | 8.41 |
| INITUSDT | 2026-12-19T22:00 | OPEN | +5.20 | open | +12.86 | 13.06 |
cut 8 %: blocked 2 · Σ -17.8 · avg -8.89 | kept 4 · Σ -12.4 · avg -3.11
cut 10 %: blocked 1 · Σ -9.7 · avg -9.66 | kept 5 · Σ -20.6 · avg -4.11
cut 12 %: blocked 1 · Σ -9.7 · avg -9.66 | kept 5 · Σ -20.6 · avg -4.11

## ② BACKTEST — today's exit, today's one-per-coin set: 2025-26 109 · 2021-24 49 · ATR missing 0
ATR(1h) at entry distribution (today's set): 2025-26: p50 4.88 / p90 8.31 / max 38.47 · 2021-24: p50 3.56 / p90 5.41 / max 13.09
breakeven WR 2025-26: |avg loss| 8.52 / (avg win 47.84 + 8.52) = 15% · full set WR 36%
breakeven WR 2021-24: |avg loss| 8.04 / (avg win 21.01 + 8.04) = 28% · full set WR 51%

### Buckets (blocked = ATR ≥ cut)
| era | slice | N | WR | avg | w/o best 3 | median | exit stop / trail / fade-end | giants ≥+30 | days |
|---|---|---|---|---|---|---|---|---|---|
| 2025-26 | all | 109 | 36% | +11.65 | +6.40 | -7.70 | 52% / 39% / 8% | 18 | 102 |
| 2025-26 | ATR ≥ 8 | 14 | 21% | +14.66 | -9.93 | -10.09 | 79% / 21% / 0% | 3 | 13 |
| 2025-26 | ATR ≥ 10 | 9 | 33% | +28.41 | -9.80 | -10.09 | 67% / 33% / 0% | 3 | 8 |
| 2025-26 | ATR ≥ 12 | 6 | 50% | +47.69 | -9.44 | +28.50 | 50% / 50% / 0% | 3 | 5 |
| 2025-26 | ATR < 10 | 100 | 36% | +10.14 | +4.58 | -7.36 | 51% / 40% / 9% | 15 | 95 |
| 2025 | all | 62 | 39% | +5.79 | +1.64 | -3.93 | 45% / 48% / 6% | 7 | 59 |
| 2025 | ATR ≥ 8 | 3 | 0% | -10.12 | +nan | -10.10 | 100% / 0% / 0% | 0 | 3 |
| 2025 | ATR ≥ 10 | 1 | 0% | -10.10 | +nan | -10.10 | 100% / 0% / 0% | 0 | 1 |
| 2025 | ATR ≥ 12 | 0 | – | – | – | – | – | 0 | – |
| 2025 | ATR < 10 | 61 | 39% | +6.05 | +1.84 | -3.30 | 44% / 49% / 7% | 7 | 58 |
| 2026 | all | 47 | 32% | +19.38 | +7.24 | -9.02 | 62% / 28% / 11% | 11 | 43 |
| 2026 | ATR ≥ 8 | 11 | 27% | +21.42 | -9.86 | -10.09 | 73% / 27% / 0% | 3 | 10 |
| 2026 | ATR ≥ 10 | 8 | 38% | +33.22 | -9.74 | -9.12 | 62% / 38% / 0% | 3 | 7 |
| 2026 | ATR ≥ 12 | 6 | 50% | +47.69 | -9.44 | +28.50 | 50% / 50% / 0% | 3 | 5 |
| 2026 | ATR < 10 | 39 | 31% | +16.54 | +2.08 | -9.02 | 62% / 26% / 13% | 8 | 37 |
| 2021-24 | all | 49 | 51% | +6.78 | +3.45 | +1.28 | 27% / 63% / 10% | 7 | 47 |
| 2021-24 | ATR ≥ 8 | 1 | 0% | -8.19 | +nan | -8.19 | 100% / 0% / 0% | 0 | 1 |
| 2021-24 | ATR ≥ 10 | 1 | 0% | -8.19 | +nan | -8.19 | 100% / 0% / 0% | 0 | 1 |
| 2021-24 | ATR ≥ 12 | 1 | 0% | -8.19 | +nan | -8.19 | 100% / 0% / 0% | 0 | 1 |
| 2021-24 | ATR < 10 | 48 | 52% | +7.10 | +3.71 | +2.02 | 25% / 65% / 10% | 7 | 47 |

### Removal case at 0.75 × 5× (X 0.914): %/day · max DD · worst day — before → after blocking ATR ≥ cut
| era | before | block ≥ 8 | block ≥ 10 | block ≥ 12 |
|---|---|---|---|---|
| 2025-26 | +0.942 · -53.5 · -18.5 | +0.838 · -55.7 · -18.4 | +0.764 · -63.4 · -18.5 | +0.721 · -66.8 · -18.5 |
| 2021-24 | +0.222 · -37.6 · -16.7 | +0.230 · -37.6 · -9.4 | +0.230 · -37.6 · -9.4 | +0.230 · -37.6 · -9.4 |

### Frozen bar on the 10 % cut
① WR 33% vs breakeven 15% → False · ② P(avg < 0) day-boot 0.073 → False · ③ days 8 · top pair 17% · top day 34% of the loss → True · ④ N 9 → False · ⑤ 2021-24 blocked 1 avg -8.19 → NOT TESTABLE · ⑥ %/day not lower both eras → False
VERDICT: NO CHANGE

blocked rows at the primary cut (pair · era · ATR · result · exit) — for audit only:
  SOLUSDT 2022-11-10 · ATR 13.1 · -8.2 · stop
  BASUSDT 2025-10-22 · ATR 10.6 · -10.1 · stop
  ARCUSDT 2026-02-05 · ATR 10.6 · -10.3 · stop
  POWERUSDT 2026-02-24 · ATR 14.6 · +168.5 · trail
  BULLAUSDT 2026-04-11 · ATR 23.1 · -8.2 · stop
  EVAAUSDT 2026-07-10 · ATR 11.0 · -10.1 · stop
  EVAAUSDT 2026-07-12 · ATR 38.5 · +65.1 · trail
  AKEUSDT 2026-11-06 · ATR 13.5 · +80.8 · trail
  AKEUSDT 2026-11-10 · ATR 15.5 · -10.1 · stop
  JCTUSDT 2026-11-10 · ATR 15.0 · -10.1 · stop
