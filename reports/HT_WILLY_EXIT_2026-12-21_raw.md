# HT_WILLY_EXIT 2026-12-21 — raw (pre-registration: reports/HT_WILLY_EXIT_2026-12-21_PREREG.md)

**N reconcile:** cohort 45 → priced 45 (master 13 · batch 32) · runner-eligible (1h EMA20 < EMA200) 18 · WILLY target T median +1.25 (T = +1.25 floor on 25)

**Parity (TODAY walk vs booked):** same sign 100% · mean gap -0.07 · kinds {'TP': 30, 'STOP': 15}

| block | exit | N · WR · %/fill · Σ | Δ vs today | LOO Δ range | Δ w/o best 1 | stops saved / TPs cut | DCR %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|---|---|
| master | TODAY | 13 · 85% · +4.45 · Σ +57.8 | +0.00 | +0.00 … +0.00 | +0.00 | 0 / 0 | +5.42 | 0.0 | 0.0 |
| master | W_FULL | 13 · 54% · +1.78 · Σ +23.1 | -2.67 | -3.29 … -2.39 | -3.29 | 1 / 9 | +2.18 | 0.0 | 0.0 |
| master | W_NORUN | 13 · 92% · +2.21 · Σ +28.7 | -2.24 | -2.87 … -2.03 | -2.87 | 1 / 9 | +2.71 | 0.0 | 0.0 |
| master | W_TARGET | 13 · 92% · +2.21 · Σ +28.7 | -2.24 | -2.87 … -2.03 | -2.87 | 1 / 9 | +2.71 | 0.0 | 0.0 |
| batch | TODAY | 32 · 59% · +1.90 · Σ +60.7 | +0.00 | +0.00 … +0.00 | +0.00 | 0 / 0 | +2.37 | -16.9 | -6.0 |
| batch | W_FULL | 32 · 69% · +1.00 · Σ +31.9 | -0.90 | -1.13 … -0.74 | -1.13 | 9 / 17 | +1.31 | -11.6 | -6.0 |
| batch | W_NORUN | 32 · 88% · +1.14 · Σ +36.4 | -0.76 | -0.99 … -0.60 | -0.99 | 9 / 17 | +1.50 | -11.6 | -6.0 |
| batch | W_TARGET | 32 · 88% · +1.56 · Σ +50.0 | -0.33 | -0.54 … -0.19 | -0.54 | 9 / 16 | +2.06 | -11.6 | -6.0 |
| batch w/o EDEN | TODAY | 31 · 61% · +2.09 · Σ +64.8 | +0.00 | +0.00 … +0.00 | +0.00 | 0 / 0 | +2.64 | -11.6 | -6.0 |
| batch w/o EDEN | W_FULL | 31 · 71% · +1.03 · Σ +31.9 | -1.06 | -1.31 … -0.90 | -1.31 | 8 / 17 | +1.35 | -11.6 | -6.0 |
| batch w/o EDEN | W_NORUN | 31 · 87% · +1.13 · Σ +35.1 | -0.96 | -1.20 … -0.80 | -1.20 | 8 / 17 | +1.49 | -11.6 | -6.0 |
| batch w/o EDEN | W_TARGET | 31 · 87% · +1.57 · Σ +48.8 | -0.52 | -0.74 … -0.38 | -0.74 | 8 / 16 | +2.06 | -11.6 | -6.0 |
| both | TODAY | 45 · 67% · +2.63 · Σ +118.5 | +0.00 | +0.00 … +0.00 | +0.00 | 0 / 0 | +3.04 | -16.9 | -6.0 |
| both | W_FULL | 45 · 64% · +1.22 · Σ +55.0 | -1.41 | -1.59 … -1.31 | -1.59 | 10 / 26 | +1.45 | -11.6 | -6.0 |
| both | W_NORUN | 45 · 89% · +1.45 · Σ +65.1 | -1.19 | -1.36 … -1.08 | -1.36 | 10 / 26 | +1.73 | -11.6 | -6.0 |
| both | W_TARGET | 45 · 89% · +1.75 · Σ +78.7 | -0.88 | -1.05 … -0.80 | -1.05 | 10 / 25 | +2.08 | -11.6 | -6.0 |

**Bar (W_FULL Δ > 0 and w/o best 1 > 0, master AND batch):** master FAIL · batch FAIL → **NO CHANGE**

Exit kinds W_FULL: {'TRAIL': 18, 'TP': 18, 'STOP': 5, 'LATE': 4} · W_NORUN: {'TP': 36, 'STOP': 5, 'LATE': 4} · W_TARGET: {'TP': 40, 'STOP': 5}

Today's outcome × W_FULL outcome (counts):

W_FULL_k  LATE  STOP  TP  TRAIL
TODAY_k                        
STOP         1     5   5      4
TP           3     0  13     14

Mean %/fill by today's outcome: today STOP (15): today -4.10 → W_FULL -0.87 · today TP (30): today +6.00 → W_FULL +2.26

EDEN 12-21: T +1.25 · today -4.10 (STOP) → W_FULL +0.00 (TRAIL)

