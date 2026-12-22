# HT_GAP_ENTRY 2026-12-21 — raw (pre-registration: reports/HT_GAP_ENTRY_2026-12-21_PREREG.md)

**N reconcile:** 381 fills · P0 scored 381 · REAL master 13 · REAL batch 32 · BT 2025 120 · BT 2026 216
**HT breakeven WR (all 381, today's exit):** avg win +5.97 · avg loss −4.10 → **40.7 %**

## B1 −1.0 < P0 ≤ −0.5 (primary)

| set | blocked N · WR · %/fill | kept before → after: N · WR · %/fill | DCR %/day before → after | max DD | worst day | LOO Δ %/fill (kept) |
|---|---|---|---|---|---|---|
| REAL master | 0 | 13 · 85% · +4.45 → 13 · 85% · +4.45 | +5.42 → +5.42 | 0.0 → 0.0 | 0.0 → 0.0 | +0.000 … +0.000 |
| REAL batch | 2 · 0% · -4.10 | 32 · 59% · +1.90 → 30 · 63% · +2.30 | +2.37 → +2.75 | -16.9 → -6.0 | -6.0 → -6.0 | +0.132 … +0.265 |
| BT 2025 | 11 · 27% · -1.35 | 120 · 42% · +0.15 → 109 · 44% · +0.31 | -0.02 → +0.05 | -50.8 → -44.1 | -12.0 → -12.0 | +0.090 … +0.175 |
| BT 2026 | 14 · 21% · -1.94 | 216 · 38% · -0.22 → 202 · 40% · -0.10 | -0.38 → -0.25 | -84.8 → -78.3 | -18.0 → -12.0 | +0.107 … +0.154 |

**Locked bar, pooled cohort 27 · 22% · -1.86:**

- ① WR < breakeven: 22 % vs 40.7 % → pass
- ② P(avg < 0) ≥ 0.95 (day-clustered): 0.978 (avg -1.86) → pass
- ③ ≥ 8 windows: 27 days → pass
- ③ no day / pair ≥ 50 % of the loss: top day 5 % · top pair 10 % → pass
- ④ N ≥ 15: 27 → pass
- consistency: BT 2025 avg < 0: -1.35 → pass
- consistency: BT 2026 avg < 0: -1.94 → pass
- consistency: REAL avg ≤ 0: 2 · -4.10 → pass

**B1 −1.0 < P0 ≤ −0.5 (primary): PASS → observe-only line (bands were seen; operator decides)** (8 / 8)

Blocked real fills: REAL batch EDENUSDT 2026-12-21 P0 -0.92 → -4.10; REAL batch INITUSDT 2026-12-19 P0 -0.61 → -4.10

## B2 P0 ≤ −0.2

| set | blocked N · WR · %/fill | kept before → after: N · WR · %/fill | DCR %/day before → after | max DD | worst day | LOO Δ %/fill (kept) |
|---|---|---|---|---|---|---|
| REAL master | 4 · 50% · +0.95 | 13 · 85% · +4.45 → 9 · 100% · +6.00 | +5.42 → +5.04 | 0.0 → 0.0 | 0.0 → 0.0 | -0.658 … +0.183 |
| REAL batch | 10 · 60% · +1.96 | 32 · 59% · +1.90 → 22 · 59% · +1.87 | +2.37 → +1.64 | -16.9 → -6.0 | -6.0 → -6.0 | -0.765 … -0.439 |
| BT 2025 | 35 · 26% · -1.50 | 120 · 42% · +0.15 → 85 · 49% · +0.84 | -0.02 → +0.24 | -50.8 → -36.2 | -12.0 → -12.0 | +0.408 … +0.492 |
| BT 2026 | 63 · 35% · -0.57 | 216 · 38% · -0.22 → 153 · 40% · -0.07 | -0.38 → -0.16 | -84.8 → -66.1 | -18.0 → -12.0 | +0.149 … +0.196 |

**Locked bar, pooled cohort 112 · 35% · -0.58:**

- ① WR < breakeven: 35 % vs 40.7 % → pass
- ② P(avg < 0) ≥ 0.95 (day-clustered): 0.911 (avg -0.58) → FAIL
- ③ ≥ 8 windows: 99 days → pass
- ③ no day / pair ≥ 50 % of the loss: top day 3 % · top pair 4 % → pass
- ④ N ≥ 15: 112 → pass
- consistency: BT 2025 avg < 0: -1.50 → pass
- consistency: BT 2026 avg < 0: -0.57 → pass
- consistency: REAL avg ≤ 0: 14 · +1.67 → FAIL

**B2 P0 ≤ −0.2: FAIL → NO CHANGE** (6 / 8)

Blocked real fills: REAL master ICNTUSDT 2026-11-08 P0 -0.24 → -4.10; REAL master BLURUSDT 2026-10-30 P0 -7.06 → +6.00; REAL master INITUSDT 2026-11-12 P0 -0.45 → +6.00; REAL master ONEUSDT 2026-11-12 P0 -2.09 → -4.10; REAL batch EDENUSDT 2026-12-21 P0 -0.92 → -4.10; REAL batch INITUSDT 2026-12-19 P0 -0.61 → -4.10; REAL batch OUSDT 2026-12-18 P0 -7.21 → +6.00; REAL batch OUSDT 2026-12-17 P0 -0.26 → -4.10; REAL batch NOTUSDT 2026-12-17 P0 -4.64 → +6.00; REAL batch VANAUSDT 2026-12-02 P0 -5.35 → +6.00; REAL batch EVAAUSDT 2026-11-29 P0 -0.21 → +6.00; REAL batch CYBERUSDT 2026-11-20 P0 -8.13 → +6.00; REAL batch YBUSDT 2026-11-19 P0 -3.95 → -4.10; REAL batch IRYSUSDT 2026-11-19 P0 -1.97 → +6.00

## B3 P0 ≤ −1.0

| set | blocked N · WR · %/fill | kept before → after: N · WR · %/fill | DCR %/day before → after | max DD | worst day | LOO Δ %/fill (kept) |
|---|---|---|---|---|---|---|
| REAL master | 2 · 50% · +0.95 | 13 · 85% · +4.45 → 11 · 91% · +5.08 | +5.42 → +5.23 | 0.0 → 0.0 | 0.0 → 0.0 | -0.500 … +0.342 |
| REAL batch | 6 · 83% · +4.32 | 32 · 59% · +1.90 → 26 · 54% · +1.34 | +2.37 → +1.31 | -16.9 → -16.9 | -6.0 → -6.0 | -0.968 … -0.642 |
| BT 2025 | 16 · 19% · -2.21 | 120 · 42% · +0.15 → 104 · 46% · +0.52 | -0.02 → +0.15 | -50.8 → -39.0 | -12.0 → -12.0 | +0.262 … +0.347 |
| BT 2026 | 28 · 43% · +0.23 | 216 · 38% · -0.22 → 188 · 38% · -0.29 | -0.38 → -0.38 | -84.8 → -83.3 | -18.0 → -18.0 | -0.049 … -0.002 |

**Locked bar, pooled cohort 52 · 40% · -0.02:**

- ① WR < breakeven: 40 % vs 40.7 % → pass
- ② P(avg < 0) ≥ 0.95 (day-clustered): 0.506 (avg -0.02) → FAIL
- ③ ≥ 8 windows: 47 days → pass
- ③ no day / pair ≥ 50 % of the loss: top day 6 % · top pair 10 % → pass
- ④ N ≥ 15: 52 → pass
- consistency: BT 2025 avg < 0: -2.21 → pass
- consistency: BT 2026 avg < 0: +0.23 → FAIL
- consistency: REAL avg ≤ 0: 8 · +3.48 → FAIL

**B3 P0 ≤ −1.0: FAIL → NO CHANGE** (5 / 8)

Blocked real fills: REAL master BLURUSDT 2026-10-30 P0 -7.06 → +6.00; REAL master ONEUSDT 2026-11-12 P0 -2.09 → -4.10; REAL batch OUSDT 2026-12-18 P0 -7.21 → +6.00; REAL batch NOTUSDT 2026-12-17 P0 -4.64 → +6.00; REAL batch VANAUSDT 2026-12-02 P0 -5.35 → +6.00; REAL batch CYBERUSDT 2026-11-20 P0 -8.13 → +6.00; REAL batch YBUSDT 2026-11-19 P0 -3.95 → -4.10; REAL batch IRYSUSDT 2026-11-19 P0 -1.97 → +6.00

