# SIZING — the smallest of three limits (2026-12-10, deep review applied)

K = multiple of today's size (today 5× → K 1.6 = 8×, K 2.0 = 10×). Kelly = growth-optimal size on the fills shown. Worst-day budget −20 % of the account. **Allowed = min(① edge on real fills, ② liquidation, ③ worst day — B28 book and the backtest replayed through the live 4-position book).** The backtest Kelly is a cross-check (a caveat, never a veto). Caveats: per-fill Kelly assumes independent one-at-a-time bets (clustered stops → true Kelly lower); WILLY's master fills are the ones its filters were fitted on (in-sample); 'admitted' priced HT setups are excluded from the edge.

## HT — today 0.75 invest × 5× · notional ≈ 91 % of the account · max stop 4 % → one full stop ≈ 3.7 % of the account

| Evidence | N | WR | Avg % | Full Kelly K | ½ Kelly K |
|---|---|---|---|---|---|
| Real fills (master 13 + B28 16; 3 priced 'admitted' excluded) | 29 | 76% | +3.60 | 15.65 (78×) | 7.83 (39×) |
| Real fills, pessimistic (bootstrap 5th pct) | | | | 9.65 (48×) | 4.82 (24×) |
| Real fills, Wilson-floor Kelly (CLAUDE.md rule; WR floor 61%) | | | | 9.04 (45×) | 4.52 (23×) |
| Backtest, all half-years (cross-check) | 336 | 39% | -0.10 | 0 (no edge) | 0 (no edge) |
| · 2025-H1 | 47 | 34% | -0.67 | 0 (no edge) | 0 (no edge) |
| · 2025-H2 | 73 | 48% | +0.75 | 3.35 (17×) | 1.68 (8×) |
| · 2026-H1 | 82 | 32% | -0.87 | 0 (no edge) | 0 (no edge) |
| · 2026-H2 | 134 | 41% | +0.09 | 0.40 (2×) | 0.20 (1×) |

| Limit | K | Leverage at today's invest | One full stop (% of account) |
|---|---|---|---|
| ① Edge — real fills: ½ × pessimistic Kelly | 4.82 (24×) | 24.1× | 17.6 % |
| ① cross-check — backtest ½ Kelly (caveat, not a veto) | 0 (no edge) | 0.0× | 0.0 % |
| ② Liquidation (≤ 14.3× at 0.5 % maintenance; 11.1× at a 2.5 % small-cap tier) | 2.86 (14×) | 14.3× | 10.4 % |
| ③ Worst day ≥ −20 % — B28 book | 5.30 (27×) | 26.5× | 19.4 % |
| ③ Worst day ≥ −20 % — backtest through the live 4-position book (worst day at today's size -11.3 %; uncapped -11.3 %) | 1.78 (9×) | 8.9× | 6.5 % |

**Allowed size:** K 1.78 → **8.9×** (binding: worst day)
Backtest through the 4-position book keeps 336 of 336 fills · max drawdown at today's size -70 % (uncapped -70 %).

## WILLY — today 0.75 invest × 5× · notional ≈ 91 % of the account · max stop 4 % → one full stop ≈ 3.7 % of the account

| Evidence | N | WR | Avg % | Full Kelly K | ½ Kelly K |
|---|---|---|---|---|---|
| Real fills (master 24 + B28 4) | 28 | 93% | +1.98 | 23.00 (115×) | 11.50 (58×) |
| Real fills, pessimistic (bootstrap 5th pct) | | | | 15.50 (78×) | 7.75 (39×) |
| Real fills, Wilson-floor Kelly (CLAUDE.md rule; WR floor 81%) | | | | 18.90 (95×) | 9.45 (47×) |
| Backtest, all half-years (cross-check) | 538 | 60% | -0.06 | 0 (no edge) | 0 (no edge) |
| · 2025-H1 | 92 | 62% | -0.08 | 0 (no edge) | 0 (no edge) |
| · 2025-H2 | 174 | 50% | -0.71 | 0 (no edge) | 0 (no edge) |
| · 2026-H1 | 153 | 61% | -0.16 | 0 (no edge) | 0 (no edge) |
| · 2026-H2 | 119 | 71% | +1.02 | 7.75 (39×) | 3.88 (19×) |

| Limit | K | Leverage at today's invest | One full stop (% of account) |
|---|---|---|---|
| ① Edge — real fills: ½ × pessimistic Kelly | 7.75 (39×) | 38.8× | 28.3 % |
| ① cross-check — backtest ½ Kelly (caveat, not a veto) | 0 (no edge) | 0.0× | 0.0 % |
| ② Liquidation (≤ 14.3× at 0.5 % maintenance; 11.1× at a 2.5 % small-cap tier) | 2.86 (14×) | 14.3× | 10.4 % |
| ③ Worst day ≥ −20 % — B28 book — 4 fills, not read | — | — | — |
| ③ Worst day ≥ −20 % — backtest through the live 4-position book (worst day at today's size -27.7 %; uncapped -42.6 %) | 0.72 (4×) | 3.6× | 2.6 % |

**Allowed size:** K 0.72 → **3.6×** (binding: worst day)
Backtest through the 4-position book keeps 531 of 538 fills · max drawdown at today's size -80 % (uncapped -84 %).

## EXH — today 0.5 invest × 5× · notional ≈ 61 % of the account · max stop 6 % → one full stop ≈ 3.7 % of the account

| Evidence | N | WR | Avg % | Full Kelly K | ½ Kelly K |
|---|---|---|---|---|---|
| Real fills (master 0 + B28 45) | 45 | 60% | +1.44 | 6.35 (32×) | 3.18 (16×) |
| Real fills, pessimistic (bootstrap 5th pct) | | | | 0 (no edge) | 0 (no edge) |
| Real fills, Wilson-floor Kelly (CLAUDE.md rule; WR floor 48%) | | | | 0 (no edge) | 0 (no edge) |
| Backtest, all half-years (cross-check) | 1876 | 53% | +1.01 | 4.85 (24×) | 2.43 (12×) |
| · 2024-H1 | 17 | 53% | +1.80 | 12.25 (61×) | 6.12 (31×) |
| · 2024-H2 | 251 | 52% | +1.31 | 7.15 (36×) | 3.58 (18×) |
| · 2025-H1 | 245 | 48% | +0.52 | 2.65 (13×) | 1.33 (7×) |
| · 2025-H2 | 537 | 53% | +1.01 | 4.70 (24×) | 2.35 (12×) |
| · 2026-H1 | 362 | 52% | +0.89 | 4.35 (22×) | 2.18 (11×) |
| · 2026-H2 | 464 | 56% | +1.19 | 5.15 (26×) | 2.58 (13×) |

| Limit | K | Leverage at today's invest | One full stop (% of account) |
|---|---|---|---|
| ① Edge — real fills: ½ × pessimistic Kelly | 0 (no edge) | 0.0× | 0.0 % |
| ① cross-check — backtest ½ Kelly (caveat, not a veto) | 2.43 (12×) | 12.1× | 8.9 % |
| ② Liquidation (≤ 11.1× at 0.5 % maintenance; 9.1× at a 2.5 % small-cap tier) | 2.22 (11×) | 11.1× | 8.1 % |
| ③ Worst day ≥ −20 % — B28 book | 2.20 (11×) | 11.0× | 8.0 % |
| ③ Worst day ≥ −20 % — backtest through the live 4-position book (worst day at today's size -24.0 %; uncapped -24.0 %) | 0.83 (4×) | 4.2× | 3.0 % |

**Allowed size:** K 0.00 → **0.0×** (binding: edge)
Backtest through the 4-position book keeps 1861 of 1876 fills · max drawdown at today's size -40 % (uncapped -40 %).

## ENCORE — today 0.3 invest × 5× · notional ≈ 37 % of the account · max stop 10 % → one full stop ≈ 3.7 % of the account

| Evidence | N | WR | Avg % | Full Kelly K | ½ Kelly K |
|---|---|---|---|---|---|
| Real fills (master 0 + B28 2) | 2 | 50% | +20.23 | too few | — |
| Backtest 2021-24 (binary formula, era summary; cross-check) | 45 | 51% | +6.69 | 11.14 (56×) | 5.57 (28×) |
| Backtest 2025-26 (binary formula, era summary; cross-check) | 106 | 37% | +12.27 | 8.31 (42×) | 4.16 (21×) |
| Backtest pooled (binary formula, era summary; cross-check) | 151 | 41% | +10.61 | 9.24 (46×) | 4.62 (23×) |

| Limit | K | Leverage at today's invest | One full stop (% of account) |
|---|---|---|---|
| ① Edge — real fills: ½ × pessimistic Kelly | — | — | — |
| ① cross-check — backtest ½ Kelly (caveat, not a veto) | 4.16 (21×) | 20.8× | 15.2 % |
| ② Liquidation (≤ 7.7× at 0.5 % maintenance; 6.7× at a 2.5 % small-cap tier) | 1.54 (8×) | 7.7× | 5.6 % |
| ③ Worst day ≥ −20 % — B28 book — 2 fills, not read | — | — | — |
| ③ Worst day ≥ −20 % — backtest through the live 4-position book (worst day at today's size -7.4 %; ENCORE era summary) | 2.70 (14×) | 13.5× | 9.9 % |

**Allowed size:** not computable on real fills (too few); liquidation alone caps it at **7.7×**
ENCORE backtest at today's size (era summary): worst day -7.4 %, max drawdown -29.2 %.

## Summary (K = × today's size; allowed_lev = leverage at today's invest)

sleeve today  real_N  kelly_real_p5  kelly_wilson  kelly_bt  edge_real  liq  worst_day_b28  worst_day_bt_book4  allowed_lev
    HT    5×      29           9.65          9.04      0.00       4.82 2.86            5.3                1.78         8.88
 WILLY    5×      28          15.50         18.90      0.00       7.75 2.86            NaN                0.72         3.62
   EXH    5×      45           0.00          0.00      4.85       0.00 2.22            2.2                0.83         0.00
ENCORE    5×       2            NaN           NaN      8.31        NaN 1.54            NaN                2.70          NaN
