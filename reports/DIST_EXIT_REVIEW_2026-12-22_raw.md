# DIST_EXIT_REVIEW 2026-12-22 — raw

N 29 kept DIST fills · parity Exit B walk vs booked (pre-trail fills) +0.05 %/fill

## Exits on the same fills

| exit | size | %/fill | WR | %/day | max DD | worst day | exit kinds |
|---|---|---|---|---|---|---|---|
| all: Exit B | 0.5 × 5× | +0.90 | 41% | +0.378 | -17.1 | -7.4 | {'STOP': 17, 'TP': 12} |
| all: Exit B | 0.75 × 8× | +0.90 | 41% | +0.576 | -38.7 | -17.8 | {'STOP': 17, 'TP': 12} |
| all: trail (1m replica) | 0.75 × 8× (today) | +0.73 | 90% | +0.766 | -8.6 | -8.6 | {'TRAIL': 26, 'STOP': 3} |
| all: WILLY | 0.75 × 8× | -0.02 | 76% | -0.060 | -17.8 | -5.9 | {'TP': 22, 'STOP': 7} |
| pre-trail 27: Exit B | 0.5 × 5× | +0.23 | 37% | +0.031 | -17.1 | -7.4 | {'STOP': 17, 'TP': 10} |
| pre-trail 27: Exit B | 0.75 × 8× | +0.23 | 37% | -0.198 | -38.7 | -17.8 | {'STOP': 17, 'TP': 10} |
| pre-trail 27: trail (1m replica) | 0.75 × 8× (today) | +0.78 | 89% | +0.757 | -8.6 | -8.6 | {'TRAIL': 24, 'STOP': 3} |
| pre-trail 27: WILLY | 0.75 × 8× | -0.11 | 74% | -0.169 | -17.8 | -5.9 | {'TP': 20, 'STOP': 7} |

Trail exits at the +0.10 floor (≤ +0.15): 19 of 29 · entry ATR % median 3.95 (quartiles 2.90 … 4.36) — with ATR ≫ the best gain the line max(best − 1 × ATR, +0.10) is the floor

## KATUSDT 12-21 on Exit B (1m futures path)

- 2026-12-21T14:00:10: entry 0.002915823 · TP −10 % → 0.00262424 · stop +5.45 % → 0.00307473 · trail booked +0.08 % (DIST_TRAIL) · Exit B: TP at 15:05 UTC
  first stop touch never · worst move against before the TP +5.39 %
- 2026-12-21T14:15:12: entry 0.002783103 · TP −10 % → 0.00250479 · stop +6.00 % → 0.00295009 · trail booked +0.06 % (DIST_TRAIL) · Exit B: TP at 16:20 UTC
  first stop touch never · worst move against before the TP +1.72 %

## KAT1 vs KAT2 entry differences, read across every DIST fill (Exit B outcome)

| variable | KAT1 | KAT2 | winners median | losers median | AUC (higher = winner) |
|---|---|---|---|---|---|
| entry_dist_from_ema13_pct | +6.05 | -0.03 | +0.98 | +0.66 | 0.67 |
| entry_price_vs_ema5_pct | +0.71 | -2.21 | -1.19 | -1.09 | 0.54 |
| entry_adx_delta | +0.04 | -2.31 | -1.01 | -0.34 | 0.40 |
| entry_rsi | +79.27 | +59.95 | +63.06 | +58.89 | 0.76 |
| di_spread | +32.77 | +16.17 | +22.03 | +16.39 | 0.69 |
| entry_neg_di | +8.37 | +17.52 | +14.92 | +18.08 | 0.34 |
| entry_range_position | +80.30 | +64.70 | +65.50 | +49.60 | 0.71 |

| split (sign / natural line) | yes | no |
|---|---|---|
| price above EMA13 | 18 · 50% · +2.07 | 11 · 27% · -1.03 |
| price above EMA5 ∧ ADX rising | 6 · 67% · +4.63 | 23 · 35% · -0.08 |
| RSI 5m ≥ 70 | 5 · 80% · +6.79 | 24 · 33% · -0.33 |
