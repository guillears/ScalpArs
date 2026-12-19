# DIST fixed TP +1 / +2 / +3 / +4 % — and DIST at HT size — PRE-REGISTRATION (2026-12-19, before any outcome)

**Ask (operator, 12-19):** "For Dist, show me the WR with +1% +2% +3% and +4% FIX TP please! because if the results are good, we can increase the Dist size, to same sizing of HT!"

## Prior-study check
| What | DL | Verdict | Same? |
|---|---|---|---|
| DIST TP grid 5 / 8 / 10 | 603 | TP 10 best (+0.93 vs +0.81 / +0.60) | TP ≥ 5 |
| DIST TP 4 (backtest + batch) | 728, 732, 752 | backtest −0.46 … −0.54 / fill vs Exit B | TP 4 |
| DIST quick TP +4 within 5 min | 721 | collecting; backtest −0.15 | partial |
| **TP +1 / +2 / +3** | — | never tested on DIST | **new** |
| DIST size | 784 | real edge not proven at 95 %; backtest worst day binds at 0.95 × today | size |

## Theory (before computing)
- **The bet:** a small fixed TP raises the win rate because most DIST fills go our way first. In the batch 13 / 17 losers were ≥ +1 %; in the backtest 59 % of losers reach +2 %.
- **The cost:** every winner is capped at the TP, and the stop stays −6 %. Breakeven WR at stop −6 (net of fees): TP 1 ≈ 86 %, TP 2 ≈ 75 %, TP 3 ≈ 67 %, TP 4 ≈ 60 %.
- **Prediction:** WR rises to 60–80 %, but avg / fill falls below today's (+1.0 backtest), because the +10 winners carry DIST. A higher WR at a lower expectancy does not justify a bigger size; Kelly decides.

## Rule (frozen)
TP = +X % net maker (X = 1, 2, 3, 4) instead of today's TP. Own stop, 24 h exit and fees unchanged (the same walkers as DL 790 / 791: backtest `walk_dist` / `cost_dist` on 1m, batch scout `walk_x` conventions).

## Reads
- **Per X, batch (27, today's filters) and backtest (1,493, today's stack):** WR · breakeven WR · avg % · Σ · %/day / max DD / worst day at today's size (X 0.61) AND at HT size (X 1.46) · half-years (backtest) · Kelly at the 95 % Wilson WR floor.
- **Size bar** (CLAUDE.md "size by edge"): raising DIST to HT size needs Kelly at the pessimistic WR ≥ the HT-size X, and a backtest worst day at that size ≥ −20 %.
- **An exit change** needs the usual bar: Δ / fill > 0 with a day-clustered interval excluding 0 (Bonferroni over 4), ≥ 5 / 7 half-years positive, %/day up and max DD not deeper.
