# DIST fixed TP +1 / +2 / +3 / +4 % and DIST at HT size (2026-12-19)

Pre-registration: `reports/DIST_FIXED_TP_2026-12-19_PREREG.md` (unchanged). Code: `scripts/DIST_FIXED_TP_2026-12-19.py`. Net % per fill, own stop −6 % (or the fill's own), 24 h; no funding in the walks. %/day = daily compound; Kelly X = the size (account × per 1 % move, today 0.61, HT 1.46) that Kelly allows at the 95 % Wilson WR floor with the observed avg win / loss.

## Current batch on today's filters (parity today's walk vs booked median |gap| 0.11)

27 fills · 21 entry days

| exit | WR | breakeven WR | Wilson 95 % floor | avg % | Σ % | Δ / fill vs today | interval | %/day · DD · worst day @ today 0.61 | %/day · DD · worst day @ HT 1.46 | Kelly X at floor |
|---|---|---|---|---|---|---|---|---|---|---|
| today (TP 10 / ATR cap) | 37 % | 36 % | 24 % | +0.23 | +6.2 | – | – | +0.033 · -17.1 % · -7.4 % | -0.211 · -38.7 % · -17.8 % | -3.39 |
| fixed TP +1 % | 81 % | 85 % | 67 % | -0.21 | -5.7 | -0.44 | -2.54 … +1.53 | -0.120 · -10.5 % · -3.4 % | -0.315 · -23.9 % · -8.1 % | -23.24 |
| fixed TP +2 % | 81 % | 73 % | 67 % | +0.60 | +16.3 | +0.38 | -1.80 … +2.35 | +0.311 · -5.9 % · -3.4 % | +0.710 · -13.8 % · -8.1 % | -4.60 |
| fixed TP +3 % | 70 % | 66 % | 55 % | +0.40 | +10.9 | +0.18 | -1.83 … +1.97 | +0.196 · -7.4 % · -3.8 % | +0.406 · -17.3 % · -9.1 % | -5.73 |
| fixed TP +4 % | 59 % | 59 % | 44 % | +0.05 | +1.4 | -0.17 | -1.91 … +1.46 | -0.004 · -9.7 % · -6.5 % | -0.124 · -23.6 % · -15.7 % | -6.56 |

## Backtest (today's stack, 1m)

1493 fills · 693 entry days

| exit | WR | breakeven WR | Wilson 95 % floor | avg % | Σ % | Δ / fill vs today | interval | half-years Δ>0 | %/day · DD · worst day @ today 0.61 | %/day · DD · worst day @ HT 1.46 | Kelly X at floor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| today (TP 10 / ATR cap) | 43 % | 35 % | 41 % | +1.09 | +1624.4 | – | – | – | +0.682 · -54.9 % · -21.5 % | +1.242 · -92.0 % · -51.7 % | +1.88 |
| fixed TP +1 % | 86 % | 85 % | 85 % | +0.09 | +136.3 | -1.00 | -1.40 … -0.56 | 0/7 | +0.059 · -25.1 % · -9.0 % | +0.110 · -52.4 % · -21.6 % | +0.24 |
| fixed TP +2 % | 75 % | 71 % | 74 % | +0.26 | +387.8 | -0.83 | -1.23 … -0.42 | 0/7 | +0.174 · -22.3 % · -9.9 % | +0.358 · -50.1 % · -23.7 % | +1.68 |
| fixed TP +3 % | 67 % | 62 % | 65 % | +0.41 | +613.1 | -0.68 | -1.02 … -0.30 | 0/7 | +0.276 · -32.1 % · -13.5 % | +0.572 · -67.8 % · -32.5 % | +2.02 |
| fixed TP +4 % | 60 % | 55 % | 58 % | +0.48 | +716.0 | -0.61 | -0.95 … -0.28 | 0/7 | +0.312 · -32.3 % · -15.9 % | +0.609 · -69.3 % · -38.3 % | +1.72 |

## Verdict

- TP +1: WR 86 % · +0.09 / fill vs today +1.09 · Kelly X at floor +0.24 (< HT size 1.46) · worst day at HT size -21.6 %
- TP +2: WR 75 % · +0.26 / fill vs today +1.09 · Kelly X at floor +1.68 (≥ HT size 1.46) · worst day at HT size -23.7 %
- TP +3: WR 67 % · +0.41 / fill vs today +1.09 · Kelly X at floor +2.02 (≥ HT size 1.46) · worst day at HT size -32.5 %
- TP +4: WR 60 % · +0.48 / fill vs today +1.09 · Kelly X at floor +1.72 (≥ HT size 1.46) · worst day at HT size -38.3 %
