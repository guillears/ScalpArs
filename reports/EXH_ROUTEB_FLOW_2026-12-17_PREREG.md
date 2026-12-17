# EXH — order flow at the signal from Route B (four theory mechanisms) — PRE-REGISTRATION (2026-12-17)

Written before any feature was joined to an outcome. Operator: "yes … pre-register and run the four-mechanism Route B order-flow study on EXH,
including the priced blocked signals". Research only — the only possible verdicts are **OBSERVE LINE** (operator decides) or **NOTHING**;
no order-book history exists before 2026-11-19, so no backtest can confirm a result and nothing can be armed from this study.

## Prior (not repeated)
EXH W/L on every stamped variable 1D / 2D / 3D (DL 735 / 752 / 759: no separator) · BTC-state blocks (DL 650 / 694 / 760 armed; 759 / 763 / 769
FAIL) · late / taken / noise (757) · coin funding (758) · re-short after a stop (694 / 735) · every exit family (753 closed). Route B order flow
was read for DIST / Flatbase (DL 726 B29_FB_DIST_ROUTEB: nothing) and for exits (DL 626 / 716 / 746), never at the EXH entry. New here: the
book, tape, liquidations, OI and positioning in the 30 minutes before each EXH signal.

## Theory — what an EXH short bets on
EXH shorts a FRENZY coin after the spike's 15m RSI falls back under 70 with the volume decaying: the buyers are spent, longs are trapped above,
price drifts down to TP 7. It loses when the buying is NOT spent — a second leg / short squeeze takes the coin through the stop, usually within
the first hour (59 % of batch losers). Four mechanisms, each with its sign fixed now:

| # | Mechanism | Feature (window = the 30 one-minute rows before the signal minute T; T = the 15m close the engine judged) | Loser side |
|---|---|---|---|
| M1 | **Squeeze building** — shorts already being liquidated, aggressive buying coming back | **F1a** short-liquidation $ in the last 15 min ÷ traded $ in the last 15 min · **F1b** taker-buy share of the last 5 min − taker-buy share of the 30 min | HIGH |
| M2 | **Sellers in control** — the tape and the book lean to the sell side | **F2a** taker-sell share of the last 15 min · **F2b** ask share of resting depth within 0.5 % (ask ÷ (bid + ask)), mean of the last 5 min | LOW |
| M3 | **Thin ask side** — little resting supply above, a small buy push runs the stop | **F3a** cost (bps) to BUY $10,000 at market, mean of the last 5 min · **F3b** ask $ within 1 % ÷ bid $ within 1 %, last 5 min | F3a HIGH · F3b LOW |
| M4 | **Crowd still adding longs** — trapped longs are fuel for the fall (EXH thesis) | **F4a** OI change T−30 → T−1 (%) · **F4b** top-trader long/short POSITION ratio change T−30 → T−1 | LOW |

## Cohort
- **Real fills:** every CLOSED EXHAUSTION_SHORT fill opened ≥ 2026-11-19 23:30 UTC in exports_archive/scalpars_orders_paper_2026-12-17_12-38-29.csv,
  booked net % (fees + funding). Fills today's filters block are KEPT in the cohort (the question is order flow, not the filters).
- **Priced blocked signals:** every BLOCKED e=EXHAUSTION journal row with exh_block ∈ {EXH_BEAR80, EXH_EARLY_SPIKE, EXH_CROWDED_SHORTS,
  EXH_DD_BTCRSI, EXH_E2, EXH_SSC_OIVOL} (FRENZY universe), priced with scout_exh_ssc_oivol.price_signal (journaled decision price, own TP / SL,
  modelled slip, 24 h, ex-funding) — the machinery the revert gates use. One row per (pair, signal time); a blocked row inside the 24 h hold of an
  earlier row of the same coin is dropped (one position per coin).
- **Sensitivity only (never deciding):** EXH_NO_SPOT setups (a different coin population).
- Coverage rule: a row counts only when the recorder has the coin's book for ≥ 25 of the 30 minutes; each feature also needs its own field
  (full book / OI / positioning) — rows missing it are UNSCORED for that feature and listed, never counted as "rest".

## Tests (8 features × 2 splits = 16)
Per feature: ① median split and ② top vs bottom tercile, Δ = mean net % (loser side) − mean net % (the other side), sign fixed above.
- **Statistic:** a day-clustered t of Δ (UTC entry day = one cluster).
- **Family null:** 2,000 shuffles of the outcomes across rows *within the same UTC day*; the family threshold is the 95th percentile of the max t
  over all 16 tests (one-sided, pre-registered direction).

## Pass (ALL required, else NOTHING)
1. t on the loser side ≥ the family threshold.
2. Same sign in both halves (2026-11-19 → 12-03 · 12-04 → 12-17).
3. ≥ 8 UTC days on the loser side, no single day ≥ 50 % of the loser side's loss.
4. Real fills alone show the same sign (the blocked shadows are priced, not traded).
5. Mechanism check: the feature's loser side must lose FAST (median hold of its losers ≤ the cohort's) — else it is not the squeeze it claims.

Pass → an OBSERVE line with the frozen cut, read forward on new fills (≥ 15 zone fills on ≥ 8 days). Fail → NOTHING; the Route B EXH entry angle
is closed until a new theory.

## Validation before any number is shown
Feature parity: the recorder's mid at T−1 vs the fill's entry price (|Δ| median < 0.5 %); the scout's pricing parity on the real fills (priced vs
booked, median |diff| < 0.3) — if either fails, stop and report.
