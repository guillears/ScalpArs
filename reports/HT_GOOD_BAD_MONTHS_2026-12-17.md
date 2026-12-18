# HT — winning vs losing months (pre-registered: HT_GOOD_BAD_MONTHS_2026-12-17_PREREG.md)

```
fills 363 · coin traits matched 335 · UNSCORED for family 3 (G-generator rows, no audit row): 2026-11 18 of 41, 2026-12 10 of 10
months with ≥ 5 fills: 21 (2025-03 → 2026-12) · excluded: 2025-02 (4), 2025-09 (4)
good months 11 · bad months 10

## Part A — mechanics, fills in good vs bad months (descriptive)
| months | months N | fills | fills / month | WR | avg win | avg loss | losers closed < 1 h (losers = stops) | reached +3 % before exit (scored fills) | avg % |
|---|---|---|---|---|---|---|---|---|---|
| good | 11 | 191 | 17.4 | 50% | +6.03 | -4.08 | 71% | 61% (163) | +0.95 |
| bad | 10 | 164 | 16.4 | 32% | +5.99 | -4.05 | 67% | 49% (164) | -0.81 |
losers 214 · tagged STOP 204 · untagged (G rows) 10 · held ≥ 23 h 0

## Part B — month-level screen (Spearman ρ of the month's variable vs the month's avg net, sign-adjusted to the stated direction)
family null (5000 month permutations): 95th pct of the max sign-adjusted ρ = 0.57
| family | variable | months | ρ (sign-adjusted) | family p | 2025 months ρ | 2026 months ρ |
|---|---|---|---|---|---|---|
| coin | dip | 20 | +0.27 | 0.733 | +0.83 | -0.43 |
| coin | pre_vol | 20 | +0.24 | 0.813 | -0.02 | +0.68 |
| mkt | R2 | 21 | +0.16 | 0.951 | +0.37 | +0.15 |
| coin | f_rate | 20 | +0.05 | 1.000 | -0.37 | +0.55 |
| mkt | breadth | 21 | -0.09 | 1.000 | +0.10 | -0.13 |
| coin | cloc | 20 | -0.21 | 1.000 | -0.32 | +0.21 |
| pump | n_fills | 21 | -0.23 | 1.000 | -0.59 | -0.13 |
| mkt | btc_vs_30dh | 21 | -0.24 | 1.000 | -0.30 | -0.21 |
| coin | vs_vwap | 20 | -0.26 | 1.000 | -0.67 | +0.59 |
| mkt | btc30 | 21 | -0.34 | 1.000 | -0.62 | -0.21 |
| mkt | R3 | 21 | -0.36 | 1.000 | -0.75 | -0.18 |
| mkt | R1 | 21 | -0.37 | 1.000 | -0.80 | -0.24 |
note: the null is one-sided (theory direction). The largest |ρ| run OPPOSITE to theory (R1, R3, btc30) — untested by design, and still below the threshold in size.

VERDICT: NOTHING — no market, pump or coin variable marks HT’s bad months beyond chance (legs ③ / ④ not reached: no variable passed ① + ②)

## Seasonality (information only — 2 observations per calendar month)
                     N    WR   avg
year half                         
2025 H1 (Jan–Jun)   46  0.33 -0.81
     H2 (Jul–Dec)   73  0.48  0.75
2026 H1 (Jan–Jun)   82  0.32 -0.87
     H2 (Jul–Dec)  162  0.45  0.49

month of year (the pre-registered table; 2 observations at most per calendar month):
      N    WR   avg
moy                
1     7  0.43  0.42
2    13  0.15 -2.48
3    21  0.38 -0.15
4    38  0.26 -1.39
5    27  0.41  0.03
6    22  0.32 -1.10
7    24  0.38 -0.25
8    45  0.44  0.39
9    33  0.36 -0.37
10   47  0.40  0.03
11   58  0.57  1.68
12   28  0.54  1.32

## Month table (2026-12 is partial — data to the build date; btc30 read on the last available day)
         n_fills    WR   avg  btc30  btc_vs_30dh  breadth    R2     R3     R1   dip  vs_vwap  pre_vol  cloc  f_rate
month                                                                                                              
2025-03        7  0.29 -0.94  -2.31       -14.25    32.90 -1.98   5.25 -14.32  1.47     1.08     3.60  0.70   -0.47
2025-04       12  0.33 -0.58  14.39        -5.90    45.17 -1.70   8.44 -12.93  2.58     0.65     2.38  0.55   -0.38
2025-05       15  0.47  0.61  10.44        -2.20    65.16  0.48   8.60 -13.90  2.91     4.46     2.43  0.59    0.01
2025-06        8  0.25 -2.16   4.19        -5.34    24.03 -4.85   5.57 -12.89  2.86     1.44     2.34  0.61   -0.02
2025-07        7  0.43  0.23   9.98        -3.04    73.65  3.93  13.07 -13.71  1.74     0.92     2.32  0.58   -0.07
2025-08       10  0.50  0.95  -6.00        -7.23    45.77  0.10   9.24 -14.51  6.22     5.04     2.24  0.62   -0.09
2025-10       17  0.47  0.68  -5.02        -8.93    30.55 -4.62  20.41 -16.57  3.81     2.06     2.50  0.61   -0.09
2025-11       17  0.59  1.85 -16.16       -18.35    26.57 -1.04  14.10 -19.86  7.33     2.90     2.57  0.54   -0.01
2025-12       18  0.44  0.39  -2.07       -11.17    34.84 -2.04  12.23 -15.99  4.96     4.43     3.51  0.62   -0.24
2026-01        7  0.43  0.42  -3.88        -5.92    55.71  0.37  14.23 -14.17  2.91     2.39     5.19  0.68   -0.22
2026-02        9  0.22 -1.84 -26.24       -27.08    29.25  0.22  12.34 -15.24  5.81     3.29     1.33  0.61   -0.02
2026-03       14  0.43  0.25  -0.26        -8.79    50.35 -0.26  12.78 -15.22  2.65     2.44     2.61  0.64   -0.03
2026-04       26  0.23 -1.77  13.46        -5.05    62.00 -0.64  17.62 -17.28  5.90     2.83     2.52  0.62   -0.04
2026-05       12  0.33 -0.69  -3.21        -5.10    54.58  1.92  11.53 -15.15  3.15     3.06     2.32  0.58   -0.04
2026-06       14  0.36 -0.49 -18.46       -20.15    35.97  1.29  10.11 -17.66  2.54     1.91     2.94  0.61   -0.05
2026-07       17  0.35 -0.44  10.48        -5.14    45.68 -0.99   9.53 -17.08  5.42     3.93     1.69  0.65   -0.18
2026-08       35  0.43  0.23  23.50        -3.83    60.35  0.14  13.14 -18.60  4.35     2.19     3.19  0.62   -0.06
2026-09       29  0.38 -0.21   7.72        -4.13    74.40  5.28  13.81 -15.99  3.23     2.58     2.66  0.62   -0.07
2026-10       30  0.37 -0.35  -7.50        -5.69    43.65 -1.77  12.14 -16.55  5.01     2.57     2.79  0.65   -0.16
2026-11       41  0.56  1.61 -22.41       -19.39    23.77 -0.44   9.65 -17.76  4.73     2.36     2.93  0.54   -0.12
2026-12       10  0.70  2.98 -30.32       -34.87    29.43  4.41  15.42 -17.69   NaN      NaN      NaN   NaN     NaN
```

## Review (caveman + deep, 2026-12-18) — verdict unchanged
- **Look-ahead (disclosed):** `monthly.csv` (built by `scripts/HT_REGIME_2026-12-14.py`) holds `btc30` read on the month's last day and `btc_vs_30dh` / breadth / R1–R3 as whole-month averages — known only when the month ends, not "within the month" as the pre-registration says. They can describe a month, never drive a size switch; any future pass must be re-tested on the PREVIOUS month's values (or month-to-date at entry). With nothing passing, no number changes.
- Part A: "share reaching +3 % before the exit" added from the audit's `mfe_trade` (G rows unscored); the loser column relabelled (all 214 losers are stops: 204 tagged STOP, 10 untagged G rows, none held ≥ 23 h).
- Leg ④ (real HT fills) not computed — not reached (no variable passed ① + ②). Month-of-year table added (the pre-registered one); the year × half table stays as information.
- The null is one-sided; the three largest |ρ| run opposite to theory (R1 −0.37, R3 −0.36, btc30 −0.34; 2025 alone R1 −0.80, R3 −0.75) — untested by design and below the 0.57 threshold in size.
- Unscored fills stated: 2026-11 18 of 41, 2026-12 10 of 10 (2026-11's coin averages rest on 23 fills); 2026-12 is a partial month.
- Script re-run reproduced the original report byte-for-byte before the fixes.
