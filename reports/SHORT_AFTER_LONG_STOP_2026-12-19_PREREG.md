# Short after a same-coin long stop — PRE-REGISTRATION (2026-12-19, written before any outcome)

**Trigger (operator, 12-19):** INITUSDT. The WILLY_HT long bought at 06:00 UTC and was stopped at 06:07 (−4.06 %). The EXH short sold at 06:30 and was stopped at 06:37 (−4.44 %). Price then fell again without reaching the short's TP. In the current batch (from 11-18), 8 EXH / DIST shorts opened ≤ 3 h after a long on the same coin closed:
- 4 came after a long that lost (INIT, ZK, ENSO, YB): 4 / 4 losers, avg −6.6 %.
- 4 came after a long that won: 3 / 4 winners.

That observation is the lead. It is **in-sample and never counted**.

**Prior-study check:** the DECISION_LOG has no study of a short entered after a same-coin long stop. The nearest neighbours are different questions:
- DL 648 / 650: EXH < 0.5 h after the spike (spike age, armed).
- DL 769: shorts after a BTC 24 h drop (FAIL).
- DL 694: rebound state.
- DL 767: DIST candle / ATR (FAIL).

So everything below is new.

## Theory (first principles, written before computing)
A WILLY / HT long is a bet that the spike's buyers defend the dip. When it is **stopped**, the dip went ≥ 4 % lower in minutes. That is a flush of late longs.
- An EXH / DIST short opened right after that flush sells at the bottom of the move it is betting on. Its exhaustion / distribution signal often fires *because* of the flush itself: RSI falling from > 70, a red volume candle.
- The coin is still a hot, crowded FRENZY coin. Shorts arrive late and funding turns negative, so the next leg is often a squeeze back up through the short's stop.

**Prediction:** shorts opened soon after a same-coin long **stop** do worse than other shorts of the same sleeve.

**Control prediction:** shorts opened after a same-coin long **win** should not show this. The long reached its target, so there was no flush, and a later reversal is the normal EXH / DIST bet. If those shorts are equally bad, the effect is "a long fired on this coin recently" (coin state), not the flush, and the theory is wrong.

## Data (fixed now)
**Shorts (backtest, today's stack — the same loaders as DL 769, `scripts/SHORT_AFTER_BTC_DROP_2026-12-17.py`):**
- EXH: `exh_bt()` = B29 bt_tp_state ∩ THEORY6_ADD1 kept, today's exit `w7`, DL 760 / 761 DD × BTC-RSI block applied.
- DIST: `dist_bt()` = THEORY6_EXITS bt_dist `base_1m`.

**Longs (triggers):**
- **HT:** today's-stack cohort G-363 (`reports/HT_REGIME_2026-12-14_data/ht_signals_g363.csv`, 2025-02 → 2026-12-14). Loss = `net` < 0.
- **WILLY:** `reports/BASELINE_TRADES_WILLY_HT_2026-11-18.csv` sleeve FRENZY_WILLY (11-18 replay, 2025-01 → 2026-11-17). Loss = `net` < 0.
- The long's close time = `xt` / `exit_ms`.

**Window:** shorts entered inside the trigger files' common span, 2025-02-03 → 2026-11-16. Shorts outside it cannot be scored and are dropped from every row; their count is shown.

**Caveat (stated now):** the trigger longs are replays, not the live engine. HT is today's stack; WILLY is the 11-18 config. A long that today's engine would or would not fire is a known blind spot.

## Cells (frozen)
| cell | definition | role |
|---|---|---|
| **P1** | short entry in (long close, long close + 3 h] after a same-coin long that LOST | primary |
| S1 | same, ≤ 1 h | secondary (tighter) |
| C_win | ≤ 3 h after a same-coin long that WON (and no losing long in the window) | control |
| C_any | ≤ 3 h after any same-coin long close | information |

## Reads
- Per sleeve: EXH and DIST separately; each sleeve is its own verdict. A pooled row is information only.
- Each cell vs the rest of the sleeve: N · WR · avg net % · Σ, plus the 2025 and 2026 halves.
- Concentration: largest day and largest pair share of the cohort loss.
- Luck: draw 10,000 random same-size sets from the same sleeve's shorts, with the half-year mix matched. P(random avg ≤ cell avg).
- Real fills (current batch 11-18 → 12-19): shown as in-sample information only — the lead came from them.
- If a cell passes: per-sleeve daily compound return at one size, before → after the block, for backtest and batch, with max DD and worst day.

## Testability
A sleeve's P1 is testable only with **N ≥ 15 on ≥ 8 distinct days**. Below that, the verdict is NOT TESTABLE and no re-cut is allowed.

## Verdict bar (locked Pattern-C expectancy bar + this study's controls). P1 must pass ALL of:
1. WR below the sleeve's breakeven WR, computed on its backtest fills in the window.
2. Day-clustered bootstrap 95 % upper bound of the avg < 0.
3. ≥ 8 days; no single day or pair carries ≥ 50 % of the cohort loss.
4. N ≥ 15.
5. Worse than the rest of the sleeve in BOTH 2025 and 2026.
6. Luck p ≤ 0.05.
7. C_win does NOT show the same: C_win avg ≥ the sleeve's rest avg − 1 point, or C_win untestable.

**Pass** → an OBSERVE line on fresh fills (OBSERVE-FIRST rule; never armed from a backtest). The operator decides.
**Fail or not testable** → no change, no observe line. Re-open only on ≥ 8 new real matches.
