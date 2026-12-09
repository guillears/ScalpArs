# WILLY_HT backtest audit — are today's filters really applied? (2026-12-09, DECISION_LOG 701)

Research only, no bot change. Operator: "audit the backtest of HT please, make sure all current filters are really applied" · then
"rebuild the HT backtest with the live coin list". Scripts: `scripts/HT_BACKTEST_AUDIT_2026-12-09.py` (this audit) and
`scripts/HT_UNIVERSE_2026-12-09{,_fetch}.py` (the coin-list rebuild, full write-up `reports/HT_UNIVERSE_2026-12-09.md`).

## Question
The B28 sizing step quoted "HT's 2-year backtest −0.12 %/trade" (reports/HT_FILTER_THEORY_AUDIT_2026-11-28.csv, BACKTEST rows = the
DL 655 set: 1,142 WILLY rebuild HT signals 2025-01 → 2026-11-17 priced at today's exit). Does that backtest apply every live HT gate?

## Gate by gate

| live gate | in the backtest? | check |
|---|---|---|
| FAILED_SPIKE | ✅ | same engine function; live = rebuild on 47 / 47 real fills (HT_FAILED_SPIKE_PARITY 11-19) |
| NEAR_HIGH dip ≥ 0.7 | ✅ | true spike high on 100 % of the FAILED_SPIKE-kept rows |
| BURST | ✅ | the engine's functions |
| entry A, red bar, cold window, no-miss, turnover → HT, slots | ✅ | rebuild code read against the engine (WILLY_BACKTEST_WHY 11-18, H8) |
| one position per coin | ✅ | removes 1 row |
| exit TP +6 maker / −4 / 24 h, funding, stop slip | ✅ | today's exit, 1m path |
| bearish-day block | n/a | WILLY / HT exempt in the engine |
| MARKET_CRASH (DL 693) | ➕ added here | blocks 6 · 33 % · −0.74 |
| live coin list (FRENZY shortlist) | ➕ rebuilt (HT_UNIVERSE) | every backtest coin was on today's live list |

Result on today's stack: **335 · 39 % · −0.12 %/trade (−0.19 without the best 3) · −0.110 %/day at size 0.75 · max DD −70 %** —
2025-H1 −0.81 · 2025-H2 +0.75 · 2026-H1 −0.87 · 2026-H2 +0.09. Unchanged after the coin-list restriction (90 % range of the average
−0.57 … +0.34).

## Pricing parity (real fills vs backtest, same trades)
Real HT fills 10-23 → 11-17 re-priced at today's exit (reports/BATCH28_REVIEW_2026-12-09_data/ht_cohort.csv) vs the same entries in the
backtest: 36 of 49 found; 92 % within 0.5 pt; the 10 kept by today's filters real +4.13 vs backtest +4.14 (the backtest's own gates keep
all 10). Across all 36 matched the mean still differs (real −0.39 vs backtest +0.45; a few large per-trade gaps), and 13 of the 49 real
fills are not in the backtest at all (they averaged +2.18) — so the backtest's recall of real HT fills is ≈ 73 %, a caveat on the verdict
below. NB the master pool's `stack_pct` prices HT on WILLY's OLD +1.25 exit (stack 11-17a) — not comparable with today's exit.

## The live-window gap
Over the live weeks the backtest keeps 30 signals: taken live 11 · 73 % · +3.39 vs never taken 19 · 32 % · −0.85. The coin-list
rebuild shows WHY they were not taken:
- 8 — a past config: before DL 464 (2026-11-04) FRENZY read no Alpha-tagged coin (DOOD ×2, CAP, APR ×2, BLESS, EVAA, JCT); removed since.
- 1 (BMT, stop) — on the list, joined late after the red bar (A_NOMISS_MISSED).
- 10 — read live, not traded (recounted on reports/HT_BACKTEST_AUDIT_2026-12-09_livewindow.csv, 5 W / 5 L): dislocation 2 (CYBER, ARIA:
  both +6) · open refused 1 (KAVA +6) · green-bar wait 1 (INIT +7.0) · no WILLY journal row 1 (IDOL 06:20, +6.0) · late join after the red
  bar 2 (AKE 23:55, IDOL 20:50: stops) · FAILED_SPIKE read differently 1 (IDOL 15:35, stop) · depth guard 1 (SOPH, stop) · armed but not
  opened, cause unclear 1 (AKE 03:25, stop) — a mixed set, not a quality filter.
- Alpha vs non-Alpha coins before 11-04 (today's Alpha tags; the block itself only existed from 2026-05-05): non-Alpha 212 · −0.11 vs
  Alpha 123 · −0.15 (difference CI −0.91 … +1.01) — no quality difference.

## Correction
The first pass of this audit said the backtest "trades a wider set of coins than the live bot sees" and treated that as the likely
cause of its pessimism. The rebuild refuted it: on today's config the backtest and the live bot read the same coins.

## Meaning
HT's 2-year backtest (≈ −0.12 %/trade, flat to negative, 2026-H1 deep negative) is a fair reading of today's HT — with the caveat that it
recalls ≈ 73 % of real HT fills (the 13 it misses averaged +2.18). The strong live window
(taken signals +3.4) reflects which signals filled in those weeks — partly through causes that have since changed — not an edge the
backtest cannot see. HT stays at 0.75 in paper (operator); for going live it remains behind EXHAUSTION.
