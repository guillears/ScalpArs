# ENCORE buyers-fade arm at +15 / +20 / +25 vs +30 — PRE-REGISTRATION (2026-12-21, before any number)

**Operator (INITUSDT ENCORE 12-19 22:00 UTC, best +28.7 %, trail line ≈ +6.8 %):** "im doubting if 30% is the right arm level, or it might be
lower" · "evaluate deeply in backtest the +25% or 20 or 15 arm level for fade buyers please · if now drops to +6.8 we will loose 18 pts".

## Prior (not repeated)
- DL 677: arming chosen among 0 / 30 / 100 → cvd_div@30, confirmed on unseen 2021–24 (+0.53, p 0.05); armed DL 689.
- DL 776 (12-17): arm +10 / 15 / 20 vs +30 on today's one-per-coin set, 0.5 × 5× → all FAIL (help 2021–24 +1.3 … +1.65, hurt 2026, negative w/o best 3
  in 2025–26; studentised p F15 0.19 · F20 0.079). No crash guard.
- DL 795 (12-19): extreme ATR ≥ 10 % only — +10 sells POWER at +9.5, +15 / 20 / 50 change nothing.
- INIT itself (chat 12-21, engine function on its 1m path): +10 / 15 / 20 fire 12-20 12:30 at +21.7 %; +25 / +30 never fired (trade open).
**New here:** ① the +25 cell (never priced) · ② the DL 693 crash guard on the rows (ENCORE_CRASH_2026-12-09_blocked.csv) · ③ today's size 0.75 × 5×
· ④ breakdowns asked as "deeply": per year, by ATR(1h) at entry tercile, fires / changed trades, saved vs cut points, giants cut.
+15 / +20 are re-reads of DL 776 under ②–③; their DL 776 verdict stands unless this read passes.

## Theory
The fade sells when the run's own buying dries up at a fresh high. Lower in the run (+15 … +25) the coin is nearer its re-buy level; a fade
there is more often a pause inside a continuing run (sold early, the giant cut) than the top. Prediction: lower arms fire more often, save some
round-trips (2021–24 style) and cut 2025–26 runners → not better than +30. The INIT worry (a give-back from +28 to the trail at +6.8) is NOT
what the fade addresses: it only sells on a NEW high with fading buyers, never on a fall.

## Cells (frozen)
Today's exit (−10 net stop · 5 × ATR(1h) trail · 120 h · buyers-fade) with the fade gate G ∈ {15, 20, 25}; G = 30 = today = reference.

## Data and booking
DL 776 machinery unchanged (scripts/ENCORE_LOCK_FADE_2026-12-17.py walk: ENCORE_CRASH 1m re-buys ≥ $130M UP10, A5 line, cvd_div on 15m closes,
next-1m-open sale, fees 0.05 / slip 0.1, funding), cells swapped; R ≥ 1, CHURN skip, crash guard; one position per coin under each exit.
Parity first: G = 30 vs enc_walk FADE max |Δ| < 0.01, else stop.

## Pass (per cell, ALL — the DL 776 rule, unchanged)
Paired Δ vs today per trade (winsorised ± 100) on today's one-per-coin set: > 0 in 2025 AND 2026 AND 2021–24 · each era > 0 without its 3 best Δ ·
2021–24 day-block bootstrap max-null p ≤ 0.10 (raw and studentised both shown; the studentised one decides, DL 776 review). Then CANDIDATE
(operator decides; observe line on live fills before any arm) — else NO CHANGE. Three cells = three tries; no other arm level on this data.

**Shown (information):** each cell on its own one-per-coin set: N · WR · avg · w/o best 3 · %/day (0.75 × 5×) · max DD · worst day; fires and
changed trades; Σ saved vs Σ cut; giants (today ≥ +100) cut below +30; paired Δ by ATR(1h) tercile at entry.
