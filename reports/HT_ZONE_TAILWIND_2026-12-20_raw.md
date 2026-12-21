BTC 1 h: backtest read unreadable 0 · parity with the scout cache on the 218 overlapping fills: corr 1.000 · 30 min readable 218 of 336 (cache starts 2025-12-30)

P1 DOSE — zone fills by BTC 1 h return (both years · 2025 · 2026)
  (-9.00, -0.20]  all  18 ·  17% · -2.41 · 2025   5 ·  20% · -2.08 · 2026  13 ·  15% · -2.54
  (-0.20, -0.05]  all  14 ·  50% · +0.64 · 2025   4 ·  75% · +2.30 · 2026  10 ·  40% · -0.02
  (-0.05, +0.05]  all  14 ·  43% · +0.23 · 2025   7 ·  29% · -1.21 · 2026   7 ·  57% · +1.68
  (+0.05, +0.10]  all   9 ·  11% · -2.90 · 2025   2 ·  50% · +0.95 · 2026   7 ·   0% · -4.00
  (+0.10, +0.20]  all  12 ·  58% · +1.92 · 2025   6 ·  50% · +0.97 · 2026   6 ·  67% · +2.87
  (+0.20, +9.00]  all  13 ·  38% · -0.21 · 2025   6 ·  50% · +0.97 · 2026   7 ·  29% · -1.21

P2 ZONE vs DEEPER DIPS — tailwind (BTC 1 h > +0.10) minus not, avg net
  2025 zone      tailwind  12 ·  50% · +0.97 | not  18 ·  39% · -0.43 | Δ +1.40
  2025 dip > 1.4 tailwind  31 ·  48% · +0.85 | not  59 ·  39% · -0.11 | Δ +0.96
  2026 zone      tailwind  13 ·  46% · +0.67 | not  37 ·  27% · -1.34 | Δ +2.01
  2026 dip > 1.4 tailwind  54 ·  44% · +0.43 | not 112 ·  37% · -0.37 | Δ +0.80

P3 / P4 HORIZONS × CUTS inside the zone — Δ = BTC above the cut minus not (2025 / 2026)
  30 min +0.05: +nan / +1.25 · +0.10: +nan / +2.60 · +0.15: +nan / +2.91 · +0.20: +nan / +1.68
  1 h    +0.05: +1.57 / -0.25 · +0.10: +1.40 / +2.01 · +0.15: +1.05 / +0.95 · +0.20: +1.05 / -0.46
  4 h    +0.05: -1.51 / +1.83 · +0.10: -0.92 / +2.63 · +0.15: -1.14 / +2.00 · +0.20: -0.59 / +1.68
  luck test incl. the cut / horizon search (12 splits, outcomes shuffled in the zone): frozen candidate |Δ| 1.86 · family-wise p 0.648

P5 THE REFUSED COHORT (zone, BTC 1 h ≤ +0.10) on the locked expectancy bar — backtest 2 years
  N 55 · 53 days · WR 31% (breakeven 40 %) · avg -1.04 · P(mean < 0) 0.950 · top day 5% of the loss

P6 UNSEEN — the 12-14 independent rebuild (filt_keep, not crash) after 2026-11-17
  dip scale check: median 2.04 (expected % under the high)
  all  28 ·  64% · +2.41 · zone   5 ·  60% · +2.05 → zone tailwind   2 ·  50% · +1.17 | zone not   3 ·  67% · +2.63 · deeper dips  23 ·  65% · +2.49

REAL zone fills (crash-kept, today's exit; BTC 1 h unreadable 0)
  master 11-07 01:55 AKEUSDT      dip 1.27 · BTC 1 h +0.12 % → KEEP (tailwind) · net +6.00
  master 11-11 23:50 KGENUSDT     dip 1.28 · BTC 1 h -0.09 % → REFUSE · net +5.99
  batch  11-18 12:30 EVAAUSDT     dip 0.98 · BTC 1 h +0.13 % → KEEP (tailwind) · net -4.10
  batch  11-19 02:55 KAVAUSDT     dip 1.15 · BTC 1 h -0.10 % → REFUSE · net -4.10
  batch  11-23 14:05 MUBARAKUSDT  dip 1.33 · BTC 1 h +3.29 % → KEEP (tailwind) · net +6.00
  batch  11-26 07:35 BULLAUSDT    dip 1.00 · BTC 1 h -0.10 % → REFUSE · net +6.00
  batch  12-16 11:00 OUSDT        dip 1.12 · BTC 1 h -0.18 % → REFUSE · net -4.37
  batch  12-18 17:00 POWERUSDT    dip 1.30 · BTC 1 h +0.21 % → KEEP (tailwind) · net +6.00

BEFORE → AFTER (one size 1.46: DCR %/day over every calendar day · max DD · worst day)
  backtest 2025
    today                                          120 fills · WR  42% · avg +0.20 · DCR -0.006 %/d · max DD -47.6 % · worst day -12.0 %
    watch line: refuse zone if BTC 1 h ≤ 0         107 fills · WR  44% · avg +0.38 · DCR +0.073 %/d · max DD -40.6 % · worst day -12.0 %
    TAILWIND: refuse zone unless BTC 1 h > +0.10   102 fills · WR  43% · avg +0.31 · DCR +0.043 %/d · max DD -36.8 % · worst day -12.0 %
    refuse the whole zone (cut 1.4)                 90 fills · WR  42% · avg +0.22 · DCR +0.008 %/d · max DD -36.0 % · worst day -12.0 %
  backtest 2026
    today                                          216 fills · WR  38% · avg -0.27 · DCR -0.442 %/d · max DD -88.0 % · worst day -18.0 %
    watch line: refuse zone if BTC 1 h ≤ 0         191 fills · WR  39% · avg -0.14 · DCR -0.277 %/d · max DD -80.8 % · worst day -18.0 %
    TAILWIND: refuse zone unless BTC 1 h > +0.10   179 fills · WR  40% · avg -0.05 · DCR -0.186 %/d · max DD -75.3 % · worst day -18.0 %
    refuse the whole zone (cut 1.4)                166 fills · WR  39% · avg -0.11 · DCR -0.214 %/d · max DD -75.2 % · worst day -18.0 %
  backtest 2 years
    today                                          336 fills · WR  39% · avg -0.10 · DCR -0.210 %/d · max DD -88.0 % · worst day -18.0 %
    watch line: refuse zone if BTC 1 h ≤ 0         298 fills · WR  41% · avg +0.05 · DCR -0.091 %/d · max DD -82.3 % · worst day -18.0 %
    TAILWIND: refuse zone unless BTC 1 h > +0.10   281 fills · WR  41% · avg +0.08 · DCR -0.064 %/d · max DD -77.8 % · worst day -18.0 %
    refuse the whole zone (cut 1.4)                256 fills · WR  40% · avg +0.01 · DCR -0.096 %/d · max DD -76.3 % · worst day -18.0 %
  master B25–B27
    today                                           13 fills · WR  85% · avg +4.56 · DCR +4.884 %/d · max DD   0.0 % · worst day   0.0 %
    watch line: refuse zone if BTC 1 h ≤ 0          12 fills · WR  83% · avg +4.45 · DCR +4.380 %/d · max DD   0.0 % · worst day   0.0 %
    TAILWIND: refuse zone unless BTC 1 h > +0.10    12 fills · WR  83% · avg +4.45 · DCR +4.380 %/d · max DD   0.0 % · worst day   0.0 %
    refuse the whole zone (cut 1.4)                 11 fills · WR  82% · avg +4.30 · DCR +3.865 %/d · max DD   0.0 % · worst day   0.0 %
  current batch
    today                                           34 fills · WR  65% · avg +2.47 · DCR +3.447 %/d · max DD -11.4 % · worst day  -6.0 %
    watch line: refuse zone if BTC 1 h ≤ 0          31 fills · WR  68% · avg +2.79 · DCR +3.546 %/d · max DD -11.4 % · worst day  -6.0 %
    TAILWIND: refuse zone unless BTC 1 h > +0.10    31 fills · WR  68% · avg +2.79 · DCR +3.546 %/d · max DD -11.4 % · worst day  -6.0 %
    refuse the whole zone (cut 1.4)                 28 fills · WR  68% · avg +2.81 · DCR +3.233 %/d · max DD -11.4 % · worst day  -5.9 %
