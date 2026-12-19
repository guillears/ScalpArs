# EXH / DIST "lower the TP after X hours" — PRE-REGISTRATION (2026-12-19, written before any decay outcome)

**Ask (operator, 12-19, with MMTUSDT EXH open: peak +6.5 %, now −5.0 %, TP 7):** "for EXH and DIST we tested … if after X hours we didnt reach target to lower the TP level? Arent EXH and DIST winners faster? else, to lower TP? Analise deeply".

## Prior-study check
| What | DL | Verdict | Same as this ask? |
|---|---|---|---|
| Fixed lower TP from the start: EXH / DIST TP grids 4 / 5 / 8 | 603, 728, 730–733 | all below today's TP | no — this ask lowers the TP only LATE |
| Time stop (market exit at 6 / 8 / 12 h) | 616, 773 | fail: late trades are mostly slow winners | partly: a time stop = "TP to the current price" |
| Early cut at 30 m … 4 h when losing | 753 ⑩⑪ | fail / chance-sized | no — that cuts losers, this lowers the winner line |
| Trail / breakeven / lock | 645, 647, 11-18 | fail | no |
| Lower the TP after X minutes | 498 (FRENZY LITE / RETRY / LONG only) | no line passes | same idea, other sleeves → **new for EXH / DIST** |

**Descriptive facts already known (shown before the decay numbers; not a decay outcome):** in the today's-stack backtest, stops come FASTER than TPs (median hold: DIST stop 0.45 h vs TP 1.6 h; EXH 1.1 h vs 2.1 h). The average final result of a trade still open RISES with the time it has been open:
- DIST: +3.1 at 1 h → +4.6 at 12 h.
- EXH: +2.0 → +3.7.

## Theory (before computing)
- **For the ask:** a trade that has not hit TP after X hours has lost its momentum. Taking a smaller profit (L) when it gets there avoids the late give-back into a stop or a weak 24 h time exit.
- **Against:** late trades are the slow winners. 40–60 % of them still reach the full TP, and their average final result is the best of any group. A lower line sells them early, at L instead of the TP. It only gains on trades that touch L after X and then stop or time out below L.
- **Prediction:** most cells lose. Any gain sits at high L / late X, where few winners are cut.

## Rule (frozen)
- The TP line stays at today's TP until te + X h. After that it is L % (only when L < today's TP), a maker take-profit that needs 0.05 % through and books L.
- If price is already ≥ L in profit at te + X, the trade exits at that bar's open (taker; it books the better price).
- Stop first on a bar that touches both. The 24 h time exit and the stops are unchanged.

## Cells (12 per sleeve)
X ∈ {2, 4, 8, 12} h × L ∈ {5, 3, 1} %.

## Data
**Backtest, today's stack, re-walked on 1m:**
- DIST: the DL 752 V0 fills (`DIST_EXIT_PARITY_2026-12-14_data/bt_fills.csv.gz`, own tp0 / sl0).
- EXH: the DL 769 today's-stack keys (`exh_bt()`), TP min(20 × ATR, 7), own sl.

Each walker's today's exit is reproduced first; a fill whose re-walk misses the study's net0 by > 0.5 pts is dropped and counted. Δ = decay − today on the SAME walker. No funding in the walks: a shorter hold saves funding, so this leans slightly against the decay.

**Current batch on today's filters (real 1m futures path, scout walker):** DIST 27 / EXH 60 kept fills.

## Verdict per cell (each sleeve separately)
A cell is a **SHIP CANDIDATE** only if ALL hold on the backtest:
1. Mean Δ / fill > 0 and its day-clustered interval excludes 0 at the Bonferroni level (12 cells: two-sided 99.58 %).
2. Δ > 0 in ≥ 5 of the 7 half-years.
3. One-size %/day after ≥ before and max DD not deeper.
4. Σ Δ without the best 5 % of the changed fills > 0.

AND the batch Δ ≥ 0 (real fills lead: a backtest pass that loses on the batch → observe line only).

A cell that passes the batch only → at most an observe line, never armed. Otherwise **NO CHANGE**. The operator decides.
