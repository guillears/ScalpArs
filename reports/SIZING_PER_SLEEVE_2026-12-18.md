# Sizing per active sleeve at today's sizes — 2026-12-18

Script: scripts/SIZING_PER_SLEEVE_2026-12-18.py (re-run of DL 716's three limits with fills through 12-18, every active sleeve). K = multiple of today's size. Batch = 11-18 → 12-18 on today's filters and sizes (in-sample for the filters built on it: 30–50 % haircut). Worst-day budget −20 % of the account. Caveats in the script docstring (older-stack backtests; DIST close time assumed; Flatbase has no per-fill backtest).

## ① Today's sizes

| Sleeve | Invest × lev | Margin (% of account) | Position size = margin × leverage (% of account) | Max stop | One full stop (% of account) | Liquidation at |
|---|---|---|---|---|---|---|
| HT | 0.75 × 8× | 18 % | 146 % | −4 % | 5.8 % | ≈ −12.0 % (stop + 8.0 pts) |
| WILLY | 0.75 × 5× | 18 % | 91 % | −4 % | 3.7 % | ≈ −19.5 % (stop + 15.5 pts) |
| EXH | 0.5 × 5× | 12 % | 61 % | −6 % | 3.7 % | ≈ −19.5 % (stop + 13.5 pts) |
| DIST | 0.5 × 5× | 12 % | 61 % | −6 % | 3.7 % | ≈ −19.5 % (stop + 13.5 pts) |
| ENCORE | 0.75 × 5× | 18 % | 91 % | −10 % | 9.1 % | ≈ −19.5 % (stop + 9.5 pts) |
| Flatbase | 0.2 × 1× | 5 % | 5 % | −10 % | 0.5 % | none in range |

## ② Edge on real fills (master + batch) → Kelly

| Sleeve | Real fills (master + batch) | WR | Avg % | Breakeven WR | WR floor (95 %) | Full Kelly K | K, 5th pct | Wilson-floor Kelly K | ½ × K 5th pct → leverage at today's invest |
|---|---|---|---|---|---|---|---|---|---|
| HT | 40 (13 + 27) | 70% | +3.04 | 40% | 57% | 8.45 | 4.95 | 4.89 | 19.8× |
| WILLY | 29 (24 + 5) | 93% | +1.96 | 58% | 81% | 23.10 | 15.75 | 19.24 | 39.4× |
| EXH | 59 (0 + 59) | 56% | +1.28 | 46% | 45% | 5.45 | 0.00 | 0.00 | 0.0× |
| DIST | 26 (0 + 26) | 38% | +0.46 | 35% | 25% | 1.35 | 0.00 | 0.00 | 0.0× |
| ENCORE | 3 (0 + 3) | 67% | +14.29 | — | — | too few | — | — | — |
| Flatbase | 38 (17 + 21) | 79% | +1.58 | 69% | 66% | 58.80 | 0.00 | 0.00 | 0.0× |

## ③ Drawdowns at today's size

| Sleeve | Batch N · WR · avg | Batch %/day | Batch max DD | Batch worst day | Backtest N · avg | Backtest span | Backtest %/day | Backtest max DD | Backtest worst day | K at worst day −20 % (batch book · backtest) |
|---|---|---|---|---|---|---|---|---|---|---|
| HT | 27 · 63% · +2.30 | +2.74 | -6.0 % | -6.0 % | 336 · -0.10 | 2025-02 → 2026-11 | -0.22 | -88 % | -18.0 % | 3.30 · 1.11 |
| WILLY | 5 · 100% · +4.94 | +0.68 | 0.0 % | 0.0 % | 538 · -0.06 | 2025-01 → 2026-11 | -0.11 | -84 % | -42.6 % | — · 0.47 |
| EXH | 59 · 56% · +1.28 | +1.39 | -17.6 % | -10.2 % | 1876 · +1.01 | 2024-06 → 2026-11 | +1.14 | -40 % | -24.0 % | 2.15 · 0.83 |
| DIST | 26 · 38% · +0.46 | +0.15 | -17.1 % | -7.4 % | 1536 · +0.89 | 2023-07 → 2026-11 | +0.56 | -63 % | -21.2 % | 3.40 · 0.95 |
| ENCORE | 3 · 67% · +14.29 | +0.99 | -9.3 % | -9.3 % | 151 · +10.61 | 2022-01 → 2026-11 | +0.50 | -59 % | -18.5 % | — · 1.08 |
| Flatbase | 21 · 62% · -1.15 | -0.04 | -1.6 % | -1.1 % | — (2-yr summary 619 · 74 % · +0.97, no per-fill file) | 2024-11 → 2026-11 | — | — | — | ≥ 20 (ceiling) · — |

**Batch book, all active sleeves at today's sizes:** 141 fills · 57% · avg +1.37 · **+6.03 %/day · max DD -11.2 % · worst day -11.2 %** (31 calendar days; in-sample for the filters built on this batch).

## ④ Combined backtest book (2025-02-03 → 2026-11-13, HT · WILLY · EXH · DIST · ENCORE, today's sizes, ≤ 4 open positions)

| Book | Fills kept | %/day | Max DD | Worst day |
|---|---|---|---|---|
| Uncapped (every fill) | 3672 | +2.62 | -73.2 % | -36.1 % |
| Through the live 4-position book | 3408 | +2.41 | -63.9 % | -36.1 % |

| Sleeve inside the 4-position book | Kept / all | Avg % | Share of book $ |
|---|---|---|---|
| HT | 318 / 334 | -0.16 | -3 % |
| WILLY | 486 / 524 | +0.04 | +1 % |
| EXH | 1479 / 1579 | +0.94 | +35 % |
| DIST | 1025 / 1132 | +0.67 | +17 % |
| ENCORE | 100 / 103 | +13.04 | +50 % |

**Where the book's max drawdown came from** (2026-01-21 → 2026-02-20, -63.9 %): DIST 39 fills -38.5 % of the account · ENCORE 2 fills -11.5 % of the account · EXH 65 fills -17.7 % of the account · WILLY 25 fills -12.7 % of the account · HT 9 fills -9.4 % of the account (simple sum, not compounded).

**Worst 3 days of the book:** 2025-12-19 -36.1 % (ENCORE -9.2, EXH -14.9, HT -12.0) · 2025-11-17 -30.6 % (DIST -6.6, EXH -20.2, WILLY -3.7) · 2025-10-13 -30.5 % (DIST -17.4, ENCORE -9.3, WILLY -3.7)

Book without HT: +2.65 %/day · max DD -67.9 % · worst day -30.6 %

Book without ENCORE: +1.47 %/day · max DD -74.8 % · worst day -30.6 %

## ⑤ Allowed size = min(½ × real-fill Kelly 5th pct, liquidation, worst day) vs today

| Sleeve | Today | ① Edge (½ K 5th pct; 0 = not proven, then ignored) | ① cross-check: backtest ½ Kelly K (caveat, not a veto) | ② Liquidation | ③ Worst day (batch · backtest) | Allowed (× today) | Allowed leverage at today's invest | Verdict |
|---|---|---|---|---|---|---|---|---|
| HT | 0.75 × 8× | 2.48 | 0.00 | 1.79 (14.3×) | 3.30 · 1.11 | 1.11 | 8.9× | ≈ at the limit |
| WILLY | 0.75 × 5× | 7.87 | 0.00 | 2.86 (14.3×) | — · 0.47 | 0.47 | 2.3× | over the limit → smaller |
| EXH | 0.5 × 5× | 0.00 | 2.43 | 2.22 (11.1×) | 2.15 · 0.83 | 0.83 | 4.2× | real-fill edge not proven at 95 % (borderline for EXH / Flatbase) → size rests on the backtest; worst-day / liquidation: over the limit → smaller |
| DIST | 0.5 × 5× | 0.00 | 1.60 | 2.22 (11.1×) | 3.40 · 0.95 | 0.95 | 4.7× | real-fill edge not proven at 95 % (borderline for EXH / Flatbase) → size rests on the backtest; worst-day / liquidation: over the limit → smaller |
| ENCORE | 0.75 × 5× | — | 1.28 | 1.54 (7.7×) | — · 1.08 | 1.08 | 5.4× | edge not measurable (too few real fills); liquidation + backtest worst day: ≈ at the limit |
| Flatbase | 0.2 × 1× | 0.00 | — | 7.69 (7.7×) | ≥ 20 (ceiling) · — | 7.69 | 7.7× | real-fill edge not proven at 95 % (borderline); no per-fill backtest → liquidation / batch only: room to grow |

## ⑥ HT at 8× (today) vs 10× (operator ask 12-18)

| HT | One full stop | HT batch %/day · max DD · worst day | Batch book %/day · max DD · worst day | HT backtest %/day · max DD · worst day | Backtest book (4 positions) %/day · max DD · worst day |
|---|---|---|---|---|---|
| 8× | 5.8 % | +2.74 · -6.0 % · -6.0 % | +6.03 · -11.2 % · -11.2 % | -0.22 · -88.0 % · -18.0 % | +2.41 · -63.9 % · -36.1 % |
| 10× | 7.3 % | +3.37 · -7.5 % · -7.5 % | +6.69 · -11.2 % · -11.2 % | -0.32 · -93.9 % · -22.5 % | +2.32 · -65.8 % · -39.1 % |

HT's real-fill edge allows ≈ 20× (½ × 5th-pct Kelly) and liquidation 14×, but its 2-year backtest worst day binds at 8.9×; 27 of its 40 real fills are the batch its current filters were built on (as traded 38 · 47 % · +0.48 → today's filters 27 · 63 % · +2.30). Verdict: keep 8×; re-read at the January go-live review (DL 755) on fills after the filters froze.
