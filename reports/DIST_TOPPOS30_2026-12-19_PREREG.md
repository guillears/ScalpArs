# DIST — top traders cutting longs HARD in the last 30 min (TOPPOS30) — PRE-REGISTRATION (2026-12-19, before any backtest outcome)

**Ask (operator, 12-19):** "yes pre-register and run it, theory first", after the Route B DIST W/L read (DIST_ROUTEB_WL_2026-12-19): the lowest tercile of the 30-min top-trader position-ratio change before entry held 8 / 8 losers (−6.08 vs +0.60, t 3.12 = the family bar, p 0.075, 7 days). That read is in-sample and **never counted** here.

## Prior-study check
| What | DL | Verdict | Same? |
|---|---|---|---|
| DIST entry rule: top-trader position L/S 4 h change ≤ −0.011 (the distribution signal itself) | 586 | armed | the 4 h level, not the last-30-min speed |
| DIST pos_chg_4h / pos_ratio halves | 752 · DIST_WL_2026-12-19 ⑥ | no filter | 4 h |
| EXH top-trader 30-min cut (Route B) | 771 | REVERSED: a cut was BETTER for EXH; EXH_TOPPOS_CUT observe line | same feature, other sleeve, opposite sign |
| DIST exhaustive 1D / 2D / 3D, models, patterns (no 30-min positioning column) | 602 · 726 · 767 | nothing | new variable |

## Theory (written before computing)
DIST shorts a strong FRENZY coin (RSI1h ≥ 74) on a big red volume candle while top traders reduce their long positions over 4 h. That 4 h cut is the distribution: smart money handing longs to late buyers.

If most of that cut happens in the **last 30 minutes**, the distribution is already done. The sellers have finished, the red candle is their last print, and the shorts arrive after the supply is gone. A strong coin with no seller left above it squeezes back up through the stop: the batch losers went our way first, then gave it back.

**Prediction:** DIST fills with a sharp 30-min top-trader cut do WORSE than the rest, and more negative = worse (dose response).

**Against:** the sharp cut could equally mean distribution is accelerating — the EXH result (DL 771) went that way.

## Feature (frozen)
`F30` = top-trader position long/short ratio, newest point usable at entry minus the point ~30 min earlier. This is the live Route B rule (scout_exh_toppos_771.toppos_chg):
- a point is usable when its timestamp + 10 min ≤ entry;
- the newest usable point must be ≤ 30 min old;
- the older point is the one nearest to 30 min earlier (± 10 min).

Backtest source: the cached Binance data-archive daily metrics (`sum_toptrader_long_short_ratio`, 5-min, the same column the DIST 4 h rule reads), create_time used as the point's timestamp.

**Parity first:** the archive F30 vs the Route B F30 on the real fills where both exist. If the median |diff| is > 0.02, or the zone membership agrees on < 80 % of those fills, the backtest is INVALID and nothing is read.

## Cells
| id | definition | role |
|---|---|---|
| **Z1** | F30 ≤ −0.0818 (the batch's lower-tercile cut, frozen; never re-fit) | primary |
| Z2 | the backtest's own lowest tercile of F30 | secondary (scale-free) |
| D | quintiles of F30 | dose response (monotone check) |
| C4h | Z1 inside terciles of the 4 h change (the entry-rule variable) | confound check: the 30 min effect must hold within 4 h-change levels |

## Cohort
DIST backtest on today's stack (1,493 fills, THEORY6 bt_dist `net0` = today's exit incl. funding), DESIGN < 2025-07 ≤ HOLDOUT. Fills without a readable F30 are listed, never counted as "rest".

## Verdict bar (Z1)
The locked Pattern-C expectancy bar:
1. Zone WR < the sleeve's breakeven WR.
2. Day-clustered bootstrap 95 % upper bound of the zone avg < 0.
3. ≥ 8 distinct days, no day or pair ≥ 50 % of the zone loss.
4. N ≥ 15.

Plus this study's legs:
- worse than the rest in BOTH DESIGN and HOLDOUT;
- a day-shuffle luck test p ≤ 0.05;
- the C4h confound check holds in ≥ 2 of 3 terciles.

**Pass** → FILTER CANDIDATE (the operator decides; OBSERVE-FIRST: a live observe line on fresh fills before any arming, with the 30-min ratio read live). **Fail** → NO CHANGE. If the zone is worse but still positive → no block (breakeven-cohort rule: also read %/day / max DD before → after).
