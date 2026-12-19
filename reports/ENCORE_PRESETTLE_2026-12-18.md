# ENCORE — re-buys just before an extreme-negative funding settlement (pre-registered)

Pre-registration: reports/ENCORE_PRESETTLE_2026-12-18_PREREG.md (written before any timing feature or outcome). Script: scripts/ENCORE_PRESETTLE_2026-12-18.py. Cohort: DL 781's frozen 151 fills (crash guard, one per coin, today's exit, net incl. funding).

## Coverage
f_last scored 100% · m_next scored 100% · mechanism read scored 100% · m_next distribution (min): median 125, ≤ 15 20, ≤ 30 35
f_last ≤ −1.0 %: 4 fills · ≤ −0.3 %: 20 · ≤ 0: 66

## Cells (fires = fills; coin-days in brackets)
| cell | 2025-26 fires | 2021-24 fires | testable (≥ 8 each) | pooled N · avg % · wins · giants ≥ +30 · Σ % | rest avg % | gap | after-settle 15 min avg % |
|---|---|---|---|---|---|---|---|
| P1 | 1 (1) | 0 (0) | **NOT TESTABLE** | 1 · -8.15 · 0% · 0 · -8.2 | +10.73 | -18.88 | -7.06 |
| S1 | 5 (5) | 0 (0) | **NOT TESTABLE** | 5 · -5.76 · 20% · 0 · -28.8 | +11.17 | -16.93 | -0.47 |
| C_time | 15 (15) | 5 (5) | **NOT TESTABLE** | 20 · +2.68 · 25% · 3 · +53.6 | +11.82 | -9.14 | +1.87 |
| C_level | 4 (4) | 6 (6) | **NOT TESTABLE** | 10 · +14.95 · 60% · 3 · +149.5 | +10.30 | +4.65 | -0.40 |

## Verdict legs (only for testable P1 / S1)
- P1: NOT TESTABLE (1 / 0 fires) → no decision.
- S1: NOT TESTABLE (5 / 0 fires) → no decision.
- Neither P1 nor S1 is testable: the frozen rule says pooled numbers are description only.

## Descriptive (pooled, NOT a test)
- P1: 1 fills · stopped ≤ 60 min 1 · stopped at all 1 · years {2026: 1} · funding received at that settlement avg +2.00 %
- S1: 5 fills · stopped ≤ 60 min 1 · stopped at all 5 · years {2025: 1, 2026: 4} · funding received at that settlement avg +1.09 %

## Live ENCORE fills (information)
| pair | opened (UTC) | f_last % | min to settle | that settlement % | booked % | cell |
|---|---|---|---|---|---|---|
| RIVERUSDT | 2026-12-02T17:05 | +0.005 | +175 | +0.005 | +6.01 | — |
| EVAAUSDT | 2026-12-03T21:05 | -1.612 | +175 | -2.000 | -9.66 | C_level |
| RIVERUSDT | 2026-12-04T10:40 | +0.020 | +80 | +0.027 | -10.71 | — |
| STRKUSDT | 2026-12-08T03:05 | -0.004 | +55 | -0.005 | -10.15 | — |
| INITUSDT | 2026-12-17T15:15 | +0.005 | +45 | +0.005 | +2.41 | — |
| OUSDT | 2026-12-18T23:55 | -1.133 | +5 | -2.000 | -8.11 | P1, S1, C_time |

Chart: reports/ENCORE_PRESETTLE_2026-12-18_chart.png (each S1 fill's 1m path from 30 min before to 60 min after its settlement; black = live).

## What it means
- **The signature is rare.** The O pattern (last funding ≤ −1 %, entry ≤ 15 min before the stamp) fired ONCE in 151 backtest re-buys (BULLAUSDT 2026-04-11: −2 % stamp, −7 % in the 15 min after it, stopped in 15 min, −8.2 %) and never in 2021–24. The looser S1 fired 5 times, all in 2025-12 → 2026-04, none in 2021–24 — so nothing can be tested on unseen data.
- **What there is points the theory's way, but it is description, not evidence:** S1's 5 fills all ended on the stop (avg −5.8 % vs +11.2 % for the rest, 0 giants); with the live O fill that is 6 of 6. The chart shows the shape in 3 of 6 (BULLA, RIVER 01-06, O: a run-up into the entry, a drop at the stamp); ICNT drifted, ORCA rose after the stamp and stopped later — the post-stamp drop is not consistent (S1 after-stamp 15 min avg −0.5 %).
- **The controls keep DL 781's reading:** the same funding level far from a stamp (C_level, 10 fills) averaged +15.0 % with 3 giants — negative funding by itself is not a loser sign. Timing alone (C_time, 20 fills) averaged +2.7 % vs +11.8 % with 3 giants — weaker, also not testable (5 in 2021–24).
- **What a skip would have been worth:** S1 would have removed 5 backtest fills (Σ −28.8 %) and 0 giants, i.e. the cohort average 10.6 → 11.2 %/fill in-sample (before the 30–50 % haircut); one giant (≥ +30) is worth more than all 5 skips together.

## Verdict
**NOT TESTABLE → NO CHANGE** (frozen rule: P1 1 / 0 fires, S1 5 / 0 fires, < 8 per era). This study arms nothing. **Addendum (operator, after the verdict):** an alert-only watch line was built on the frozen S1 rule — ⏰ PRESETTLE in scripts/scout_encore_long_677.py, fresh fills from 2026-12-19 01:00 UTC, at 8 matches FILTER CANDIDATE (judged on the locked filter bar) or RETIRE (DECISION_LOG 789). Re-open: ≥ 8 S1 fires in data the rule has not seen (the archive from 2026-11-14 on plus live fills); the live stamps needed already exist (`entry_funding_rate`, `opened_at` → minutes to the next settlement from the public funding history).
