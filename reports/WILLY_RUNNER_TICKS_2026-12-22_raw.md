cohort {'BT': 127, 'LIVE': 8, 'MASTER': 10} priced {'BT': 127, 'LIVE': 8, 'MASTER': 10}
ATR rebuilt vs stamp: median |gap| 0.0 max 0.0
parity LIVE booked vs RUN on ticks: median |gap| 0.108 mean gap -0.048
      pair    T    a  booked                why   RUN RUN_why  PLAIN PLAIN_why
   ONEUSDT 1.25 1.90    0.09 WILLY_RUNNER_TRAIL  0.11   TRAIL   1.25        TP
  BARDUSDT 1.25 1.36    1.18 WILLY_RUNNER_TRAIL  1.28   TRAIL   1.25        TP
MORPHOUSDT 1.25 1.25    0.18      WILLY_LATE_TP  0.08    LATE   0.25      LATE
  STRKUSDT 2.31 2.06    0.62 WILLY_RUNNER_TRAIL  0.50   TRAIL   2.31        TP
STABLEUSDT 1.25 2.52    0.21 WILLY_RUNNER_TRAIL  0.05   TRAIL   1.25        TP
   DOTUSDT 1.25 2.40    0.15 WILLY_RUNNER_TRAIL  0.03   TRAIL   1.25        TP
    ZKUSDT 2.19 2.75   -3.76          STOP_LOSS -3.81    STOP  -3.81      STOP
  IOTXUSDT 8.00 4.90   20.72 WILLY_RUNNER_TRAIL 21.52   TRAIL   8.00        TP
     pair    T    a  booked           why   RUN RUN_why  PLAIN PLAIN_why
 SENTUSDT 2.69 1.60    1.03     FRENZY_TP  4.17   TRAIL   2.69        TP
 BLURUSDT 1.25 2.26    1.09     FRENZY_TP -0.02   TRAIL   1.25        TP
  RLCUSDT 1.25 1.35    1.08     FRENZY_TP -0.16   TRAIL   1.25        TP
 HUMAUSDT 1.25 2.99    1.25     FRENZY_TP 16.52   TRAIL   1.25        TP
   ONUSDT 1.25 3.39    1.26     FRENZY_TP -1.57   TRAIL   1.25        TP
  AINUSDT 1.25 5.09    0.25 WILLY_LATE_TP  0.17    LATE   0.25      LATE
 INITUSDT 1.25 1.77    1.25     FRENZY_TP 21.67   TRAIL   1.25        TP
    HUSDT 1.25 2.28    1.27     FRENZY_TP -0.32   TRAIL   1.25        TP
 BARDUSDT 1.51 3.13    1.52     FRENZY_TP 13.22   TRAIL   1.51        TP
BULLAUSDT 2.54 3.18   -4.02     STOP_LOSS -4.11    STOP  -4.11      STOP

| block | fills | armed | armed that end < +0.25 | PLAIN avg % | RUNNER avg % | Δ Σ pts | Δ avg | Δ Σ without best 3 | days boot P(Δ > 0) | k 1.5 Δ Σ | no floor Δ Σ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BT | 127 | 70 | 33 | -0.21 | +0.42 | +79.8 | +0.63 | +4.7 | 0.92 | +53.1 | +109.7 |
| LIVE | 8 | 6 | 3 | +1.47 | +2.47 | +8.0 | +1.00 | -5.5 | 0.65 | +7.6 | +2.2 |
| MASTER | 10 | 8 | 4 | +0.78 | +4.96 | +41.7 | +4.17 | -5.7 | 0.97 | +20.6 | +33.7 |
| REAL (MASTER + LIVE) | 18 | 14 | 7 | +1.09 | +3.85 | +49.7 | +2.76 | +0.5 | 0.97 | +28.2 | +35.9 |

BT Δ Σ by half-year: 2025-H1 +8.7 (26) · 2025-H2 -14.6 (37) · 2026-H1 +9.3 (37) · 2026-H2 +76.4 (27)
BT best 5 Δ: [('QUSDT', '2026-10-26', 31.9), ('NAORISUSDT', '2026-03-07', 22.8), ('INITUSDT', '2026-11-09', 20.4), ('HUMAUSDT', '2026-10-26', 15.3), ('BARDUSDT', '2026-11-12', 11.8)] worst 3 [-7.6, -6.3, -6.3]
REAL best Δ removed: 29.3
post-hoc: BT without the 12 fills that are also real: Σ +36.2, without best 3 -29.6 | before 2026-10-08: 111 fills Σ +8.1, without best 3 -34.4
armed BT: 22 gain avg +7.2, 48 give back avg -1.6
LIVE runner fills on ticks 6: booked − plain Σ +7.65
1m file vs ticks (BT RUNNER): file avg 0.31 ticks avg 0.42 | gap -0.11 | trailed rows file 3.09 ticks 3.11
trail exits within 1 min of arming: {'BT': 0.2, 'LIVE': 0.0, 'MASTER': 0.25}

| WILLY sleeve, backtest 0.75 × 5× | fills | WR | avg % | %/day | max DD | worst day |
|---|---|---|---|---|---|---|
| runner, 1m file (as reported 12-10) | 514 | 61% | -0.01 | -0.052 | -75 | -11.2 |
| PLAIN exit, ticks on runner coins | 514 | 69% | -0.13 | -0.117 | -74 | -11.1 |
| RUNNER, ticks | 514 | 66% | +0.02 | -0.031 | -73 | -11.1 |
