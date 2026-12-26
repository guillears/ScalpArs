# EXH — BTC ≤ −20 % under its 30-day high ∧ BTC up over 4 h (2026-12-26, research only) — NO FILTER
Pre-registration: EXH_BTC_BOUNCE_2026-12-26_PREREG.md. Today's other filters, TP 6, X 0.609, funding in; signals blocked by the armed EXH_DD_BTCRSI added back at today's exit (15 backtest, 15 older, 12 B28; pricer parity 40 / 40).
| %/day · max DD | no BTC rule | today (RSI rule) | today + 4 h rule | extra trades it blocks |
|---|---|---|---|---|
| backtest 2024-06 → 2026-11 | 0.900 · −36.8 | 0.914 · −36.8 | 0.926 · −36.8 | 24 · 46 % · −0.71 |
| older 2020-09 → 2024-05 | 0.149 · −45.7 | 0.144 · −44.8 | 0.147 · −40.7 | 16 · 44 % · −0.29 |
| B28 | 0.888 · −27.9 | 0.962 · −16.5 | 0.702 · −7.5 | 24 · 54 % · +0.67 |
| live (6 trades) | – | 1.40 · −2.7 | 1.42 · −2.6 | 2 · 50 % · +0.11 |
Crash sample 2021–22 before the spot / OI rules: 4 h up 32 · +0.93 vs down 23 · +0.57; with the other gates on only 14 trades (4 h up 7 · +1.51, 3 of them not caught by the RSI rule, all won).
- **Overlap:** the RSI rule is almost entirely inside the 4 h zone (14 of 15 · 15 of 15 · 12 of 12), so the new rule is a wider version of it.
- **Theory checks:** (a) FAILS — BTC did not keep rising: over the next 4 h it fell −0.43 / −0.23 / −0.53 %, and during the losing trades −0.17 / −0.02 / −0.30 %; (b) mixed — deeper than −25 % the backtest zone is +0.02, a bounce > 0.5 % is +0.25 there but −1.77 (10) older and
  −0.17 (15) B28; (c) holds in the backtest (+1.23 / +1.23 when BTC is not deep), not in the older years (+0.07 / +0.74); (d) holds: deep ∧ BTC falling 19 · +2.82, 16 · +0.97, 24 · +1.66, crash 7 · +1.25.
- **Isolated cell:** at the same depth the backtest gives 2 h +0.51, 4 h −0.71, 8 h +1.68 (better than its opposite), 12 h +0.74.
- **Luck:** p 0.03 alone, 0.64 inside the 64-cell grid (it is the worst cell). Pooled deep trades: up 63 · 51 % · +0.20 (90 % CI −0.78 … +1.18) vs down 63 · 65 % · +1.76, p 0.10. Inside the zone no variable separates winners (p 0.96, 107 cells).
- **The armed RSI rule under today's stack:** blocked 15 · −1.15 | 15 · +0.83 | 12 · −0.10; forward 3 · +1.92. Weaker than at arming; its frozen read stays at 10.
- **Deep ∧ BTC falling as a bigger-size group:** 63 · 65 % < the 70 % WR gate → no.
**Verdict:** fails (B28 opposite sign, luck, theory (a), neighbours). Close; no watch line. EXH_DD_BTCRSI keeps its own gate.
