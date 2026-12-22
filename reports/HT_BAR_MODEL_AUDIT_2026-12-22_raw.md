# HT bar-model audit 2026-12-22 — raw
```

BACKTEST 336 | one minute holds both +6 and −4: 0 | a level reached in the entry minute: 7 | touched +6 exactly, not through: 0
  as modelled (stop first): -0.085 % · WR 40% · -0.197 %/day · DD -85
  best case (TP first)    : -0.085 % · WR 40% · -0.197 %/day · DD -85
  entry 0.1 % worse: -0.146 % · WR 39% · -0.246 %/day · DD -89
  entry 0.2 % worse: -0.176 % · WR 39% · -0.269 %/day · DD -90
  entry 0.3 % worse: -0.357 % · WR 37% · -0.404 %/day · DD -96
  entry 0.5 % worse: -0.568 % · WR 35% · -0.561 %/day · DD -98

REAL 45 | one minute holds both +6 and −4: 0 | a level reached in the entry minute: 1 | touched +6 exactly, not through: 0
  as modelled (stop first): +2.633 % · WR 67% · +3.044 %/day · DD -17
  best case (TP first)    : +2.633 % · WR 67% · +3.044 %/day · DD -17
  as really traded, older exits included: +2.066 % · WR 71% · +2.417 %/day · DD -16
  parity, 22 fills opened on today's +6 / −4 exit: booked +1.95 vs model +1.87 · same exit 22 of 22
  real entry vs its minute's open: avg +0.10 % median +0.11 · 10.8 s into the minute · priced from the open +2.633, flips 4
  booked stops: 13 avg -3.91 worst -4.43 price-only -3.93

fill 0 s after the signal, +0 % spread: priced 336 · entry vs the open avg +0.000 % median +0.000 · -0.085 % · WR 40% · -0.197 %/day · DD -85 | same rows as modelled: -0.085 % · WR 40% · -0.197 %/day · DD -85 | results flipped 0 (win → loss 0)
   Δ avg +0.000 · day-bootstrap 90 % CI +0.00 … +0.00 · {'BT 2025': 0.0, 'BT 2026': 0.0}
fill 8 s after the signal, +0 % spread: priced 336 · entry vs the open avg -0.029 % median +0.021 · -0.176 % · WR 39% · -0.262 %/day · DD -90 | same rows as modelled: -0.085 % · WR 40% · -0.197 %/day · DD -85 | results flipped 11 (win → loss 7)
   Δ avg -0.091 · day-bootstrap 90 % CI -0.25 … +0.06 · {'BT 2025': -0.25, 'BT 2026': 0.0}
fill 8 s after the signal, +0.05 % spread: priced 336 · entry vs the open avg +0.020 % median +0.071 · -0.236 % · WR 38% · -0.307 %/day · DD -92 | same rows as modelled: -0.085 % · WR 40% · -0.197 %/day · DD -85 | results flipped 11 (win → loss 8)
   Δ avg -0.151 · day-bootstrap 90 % CI -0.31 … +0.00 · {'BT 2025': -0.25, 'BT 2026': -0.09}
fill 20 s after the signal, +0 % spread: priced 336 · entry vs the open avg +0.017 % median +0.014 · -0.205 % · WR 39% · -0.279 %/day · DD -91 | same rows as modelled: -0.085 % · WR 40% · -0.197 %/day · DD -85 | results flipped 12 (win → loss 8)
   Δ avg -0.119 · day-bootstrap 90 % CI -0.30 … +0.03 · {'BT 2025': -0.25, 'BT 2026': -0.05}
real fill with a level in its entry minute: YBUSDT filled at second 10, stop level traded after it: True, +6 after it: False, modelled STOP
```
