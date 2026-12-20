# ENCORE_LONG at EXTREME ATR(1h) — should a re-buy on a coin moving ≥ 10 % an hour be taken at all? (PREREG, 2026-12-19, written and saved BEFORE any extreme-bucket number is computed)

**Operator** (INIT ENCORE open 12-19 22:00 UTC, trail line −54 %, "+57 % is a crazy number too!" → "yes, study the extreme atr case, like this one" · "act as a true quant!"). Research only — no bot change.

## Prior-study check
| DL / report | date | tested | verdict | exit era |
|---|---|---|---|---|
| 677 | 12-01 | ENCORE built; winners vs losers 9,855 zones (DL 681) | nothing beyond CHURN | pre-fade |
| 689 | 12-03 | ratchet / frozen-ATR trail; buyers-fade @30 armed | fail / armed | today's |
| 777 | 12-18 | 3–7 × ATR on every trade, TP, spike limits | all fail | today's |
| ENCORE_TRAIL_CAP_2026-12-18 | 12-18 | trail capped 15/20/25/30 %; ATR terciles (cuts 4.23 / 5.83) as an EXIT read | all fail; high tercile (> 5.83) avg +9.93 in 2025–26, stop decides 69 % | today's |

**Genuinely NEW:** ATR(1h) at entry as an ENTRY question at the extreme (≥ 8 / 10 / 12 % of price). No study read above 5.83 %. The 12-18 tercile table (high > 5.83: +9.93 avg 2025–26, −2.23 on 4 rows 2021–24) was seen; nothing above 8 % was ever printed.

## Theory
- **For a block (round-trip mechanism):** at ATR(1h) ≥ 10 % the −10 net stop is ONE average hourly range away → ordinary noise reaches it; the 5 × ATR trail sits ≥ 50 % under the best → it cannot act until the best is > +40–60 %; the buyers-fade needs +30. So the trade is a bet "+30 % before −10 % on a coin that moves 10 % an hour" — roughly a symmetric random walk between −1 and +3 ATR barriers, which hits −1 first ≈ 75 % of the time. Unless the drift is strong, expectancy ≈ 0.75 × (−10) + 0.25 × (+30…) — positive only if the winners are large. Prediction: WR ≪ the rest, stop share ≫ the rest, median ≈ −10.
- **Against (giants mechanism):** extreme ATR = manias; the giants (EVAA, BR, FHE, POWER) were extreme-volatility coins; a few +100–700 % wins pay many −10s. Prediction if this holds: avg ≥ the rest despite a low WR, carried by ≤ 3 trades.
- The test separates them: WR / median / stop share vs avg with and without the best 3.

## Method (frozen)
- **Rows:** the 710 walked DL 776 / 777 ≥ $130M UP10 re-buys (reports/ENCORE_TRAIL_CAP_2026-12-18_data/walk.pkl, parity 0.0000 vs exit-search TODAY), live rule R ≥ 1 ∧ CHURN skip, **today's exit** (TODAY: −10 net stop, 5 × ATR(1h) trail, buyers-fade @30, 120 h), one position per coin (today's set). Eras: 2025–26 (2025 and 2026 apart) = design; 2021–24 = unseen.
- **Variable:** atr_e = ATR(1h) (mean true range of the last 14 CLOSED hours) at the entry minute ÷ entry price × 100 — no look-ahead, readable by the engine at entry (it already reads ATR(1h) for the trail).
- **Cuts (frozen, from theory):** PRIMARY **10 %** (stop = 1 ATR, trail ≥ 50 % under the best). Dose-response shown: 8 % and 12 %.
- **Current batch FIRST:** every real ENCORE_LONG fill (exports_archive/scalpars_orders_paper_2026-12-19_12-32-13.csv + the open INIT 12-19 22:00), ATR at entry computed from Binance 1m on the same definition; booked result per bucket (summaries).
- **Reads per cut × era:** blocked vs kept: N · WR · avg · avg w/o best 3 · median · exit mix (stop / trail / fade-end) · giants (≥ +30) inside · distinct days · top pair / day share of the loss. Removal case at today's ENCORE size (0.75 × 5×, X = 0.914): %/day · max DD · worst day, before → after, on today's set.
- **Breakeven WR** = |avg loss| / (avg win + |avg loss|) on today's full set, per era.

## PASS → filter CANDIDATE (locked expectancy bar, CLAUDE.md) for the 10 % cut, ALL of:
① blocked WR below the breakeven WR (2025–26) · ② blocked avg < 0 with ≥ 95 % confidence by a DAY-clustered bootstrap (4,000, seed 1219) in 2025–26 · ③ ≥ 8 distinct days and no single day / pair ≥ 50 % of the blocked loss · ④ N ≥ 15 · ⑤ 2021–24 blocked avg < 0 (same sign; if < 5 rows there → leg NOT TESTABLE → at most OBSERVE) · ⑥ removal case: %/day not lower in either era.
- All pass → filter candidate to the operator (30–50 % haircut, tight revert gate; observe-first rule decides armed vs observe).
- avg < 0 in both eras but ② fails → OBSERVE line with the 10 % cut frozen (never re-fit).
- Otherwise → NO CHANGE (extreme-ATR re-buys are where the giants come from).
**No widening:** cuts, rows and bar are fixed here; nothing is added after seeing the numbers.

## Addendum 1 (2026-12-19, written BEFORE computing it) — buyers-fade arm on the extreme-ATR re-buys
**Operator:** "you also checked this for extreme atr cases? the buyers-fade exit, once the best passes +30 % … maybe that 30 % should be different?"
**Prior:** DL 776 tested the arm at +10 / 15 / 20 vs +30 on ALL re-buys → fail (helps 2021–24, hurts 2026, negative w/o best 3). New: the arm only on ATR ≥ 10 % entries.
**Seen before writing this (disclosed):** the 10 extreme rows' best gain before exit: losers SOL +1 · BAS +35.9 · ARC +15.9 · BULLA +3 · EVAA 07-10 +14.3 · AKE 11-10 +7.6 · JCT +0.4; giants POWER +338 · EVAA 07-12 +200 · AKE 11-06 +146. So only BAS / ARC / EVAA 07-10 (and the giants) can be touched by any arm ≥ +10.
**Theory:** for — at 13 % an hour a +30 arm is ≈ 2 ATR, reached and lost within hours (BAS +36 → −10); an arm scaled to the ATR (e.g. +15) catches the fade before the round trip. Against — the giants pass +10…+30 within their first hours and pause; an earlier arm sells them on that pause.
**Cells (frozen):** fade arm +10 / +15 / +20 / +50 on ATR ≥ 10 % rows only (others unchanged at +30); same signal, stop, trail, 120 h. Walk = the CAP-study walk with the arm as a parameter (parity: arm 30 = TODAY on these rows, |Δ| < 0.0001).
**Read:** per cell Σ and avg on the 10 rows (9 + 1), giants Σ kept, the 3 touchable losers. **Bar:** none can pass — N 10, 2021–24 has 1 row → NOT TESTABLE by construction; information only. A cell that keeps all three giants AND rescues ≥ 2 of the 3 losers becomes an OBSERVE line (frozen arm), else NO CHANGE.

## Addendum 2 (2026-12-19, written BEFORE computing it) — other EXITS on the extreme-ATR re-buys
**Operator:** "i never thought on blocking the extreme atr, but yes consider other exit strategy maybe".
**Prior:** DL 776 locks (+3/5/7 → −3/0) · DL 681 locks from +10…+30 · DL 777 17 exit cells · 12-18 caps 15–30 — all on ALL re-buys, all fail. New: exits applied ONLY to ATR ≥ 10 % entries (the others keep today's exit).
**Known before writing (disclosed):** losers' best before the stop SOL +1 · BULLA +3 · JCT +0.4 · AKE 11-10 +7.6 (no exit can rescue these four — they never went up) · ARC +15.9 · EVAA 07-10 +14.3 · BAS +35.9 (rescuable); giants POWER +338 · EVAA 07-12 +200 · AKE 11-06 +146.
**Cells (frozen):** locks — once the best ≥ L, the net floor rises to F: L30→F10 · L20→F5 · L15→F0 · L10→F0; caps (already walked 12-18) CAP20 · CAP25 · CAP30; all on top of today's stop / trail / fade @30 / 120 h.
**Read:** Σ on the 10 rows, giants Σ, losers Σ. **Rule:** information only (N 10, OOS 1 row = NOT TESTABLE). A cell that keeps ≥ 90 % of the giants' Σ AND improves the losers' Σ becomes an OBSERVE line (frozen), else NO CHANGE.
