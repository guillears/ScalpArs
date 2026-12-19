# ENCORE — re-buys in the minutes before an extreme-negative funding settlement (PRE-REGISTRATION)

Written 2026-12-18, before any timing feature was computed and before any outcome of this split was read. Research only, no bot change.

## Why (the motivating trade, disclosed)
OUSDT ENCORE 12-18 23:55 UTC: the coin fell −45 % that day, funding settled at −1.04 / −1.32 / −1.13 % and then −2.00 % (the floor) at 00:00. Price ran +14.7 % in the 28 minutes before 00:00, the 23:50–23:55 bar closed +11.6 % above HT's entry, ENCORE bought at 23:55, the 00:00 bar fell −6 % on ~10× volume and the −10 stop sold at 00:05 (−$453 incl. +$111 funding received). One trade = the idea only.

## Prior work (DL 781)
Funding LEVEL was tested (last settled ≤ 0.01 %): fail; in 2026 negative funding leaned to the GIANT side (crowded shorts = squeeze fuel). Distance from the 30 / 90-day high: fail. TIMING relative to the settlement was never tested — that is the only new part here.

## Theory
- **Loser story (tested):** with funding deeply negative, shorts pay longs at each settlement. Two kinds of buying arrive in the last minutes before it and both are temporary: (a) funding harvesters buy to be long at the stamp and sell right after; (b) shorts close before the stamp to avoid paying, then re-open. That buying is not new demand, so a +10 % trigger reached just before the stamp is partly mechanical and should reverse right after it → more fast stops, fewer giants.
- **Opposing story (DL 781):** negative funding = crowded shorts = squeeze fuel → giants. Hence the controls below separate TIMING from LEVEL.
- **Mechanism check (descriptive):** for fires in the cohort, the price change from the settlement minute's open to +15 min should be negative and worse than for entries at the same funding level far from a settlement.

## Cohort (frozen)
DL 781's set, unchanged: reports/ENCORE_WL_THEORY_2026-12-18_data/eval_rows.pkl — ENCORE walk set, R ≥ 1, CHURN skip, MARKET_CRASH rows removed, one position per coin, today's exit (5 × ATR trail + buyers-fade from +30, −10 stop, 120 h), net % incl. fees, slippage and funding (`TODAY`). 2025–26 = 106 fills (DEV, seen by earlier ENCORE studies), 2021–24 = 45 (OOS).

## Variables (known at the entry minute)
- `f_last` = last funding rate settled strictly before the entry, % (Binance settlement history; NaN if > 9 h old).
- `m_next` = minutes from the entry to the next settlement (the first settlement time after the entry in the history). The schedule is published in advance; a change of interval announced inside the gap is a small look-ahead — disclosed, not corrected.
- Not used: the predicted next rate (live-known, not in the archive).

## Cells (frozen)
| cell | rule | role |
|---|---|---|
| **P1** | f_last ≤ −1.0 % ∧ m_next ≤ 15 | primary = the O signature |
| S1 | f_last ≤ −0.3 % ∧ m_next ≤ 30 | looser version |
| C_time | m_next ≤ 15 (any funding) | timing alone |
| C_level | f_last ≤ −0.3 % ∧ m_next > 60 | level without timing |

## Testability and verdict (frozen)
- A cell is TESTABLE only with ≥ 8 fires in 2021–24 AND ≥ 8 in 2025–26 (the DL 787 floor). Otherwise NOT TESTABLE: pooled numbers shown as description, no decision.
- A testable P1 / S1 is a SKIP candidate only if ALL hold: ① cohort mean net < 0 in both eras · ② cohort − rest mean < 0 in both eras · ③ one-sided day-block permutation p < 0.10 on 2021–24 · ④ Σ net of the skipped fills < 0 including any giant (≥ +30) · ⑤ leave-one-out keeps the sign of ② · ⑥ window units: fires on the same coin-day count once.
- A pass ships only as an OBSERVE line (OBSERVE-FIRST rule), never armed from this study. A fail = NO CHANGE.
- The live ENCORE fills (6 to date) are listed by cell as information.

## Outputs
reports/ENCORE_PRESETTLE_2026-12-18.md · scripts/ENCORE_PRESETTLE_2026-12-18.py (reads the cached DL 781 rows + funding files; no new fetches except missing funding).
