# HT_TREND_EXIT 2026-11-30 — pre-registration (written before any grid number; EVAA's full path to 12-01 02:30 UTC, HT_MOONSHOT / HT_CONT / HT_TRAIL6 results WERE seen)
Operator: EVAA kept going (2.40 → 19.30, +705 % in 34 h). "We were able to detect a pair like this, trades like this would have been a game changer with the right exit. Analyse in detail exit alternatives."
Prior (not repeated): DL 668 — 230 HT exits (splits, give-back of profit, 4/8/12 × ATR15, floors, fixed TP 8–100, ≤ 48 h), 21 trails armed at +6, 286 re-buy cells (TP / give-back / 4 × ATR15, 24 h); DL 636/638/647 runner lines. Half-selling not proposed (operator).
New: TREND exits (bar-close rules, structure, staleness, wide 1h trails) held up to 5 days (120 h), for A) HT itself instead of the +6 TP, B) the re-buy (HT_ENCORE).
Exits T (17): 15m close < EMA20 / 50 / 100 (15m) · 1h close < EMA20 / 50 (1h) · 15m close < lowest low of the previous 6 / 12 / 24 h · trail 3 / 5 / 8 × ATR14(1h) from the best price (ATR of closed 1h bars) · trail 20 / 30 / 40 % from the best price · no new high for 6 / 12 / 24 h.
 Close rules act on the next 1m open; only bars that close after the position is in T mode.
A (51): today's −4 stop until the +6 touch; then no sale: hard stop −4 / +0.2 / −10 net + T, cap 120 h from entry. Fills that never touch +6 = today's result (stop / 24 h).
B (6 × 17 = 102): triggers after the +6 touch, within 24 h: UP10 / UP20 / UP30 / UP50 (first 5m close ≥ +X % above HT's entry), NEWHIGH, RECLAIM (as HT_CONT); market entry 0.10 slip + taker; hard stop −10; T; cap 120 h. Control = same exits from 5 random minutes of the same 24 h window (seed 30).
Costs: taker 0.05 % + 0.10 slip on every market exit, gap-through at the bar open, real funding, stop first inside a bar.
Cohorts: backtest PASS 260 (today's filters), REFUSED 265, real 65 (master kept 12 / batch kept 13). Real fills whose 120 h is unfinished = marked at the last close (OPEN).
PASS A: Δ vs today > 0 in ≥ 3 / 4 half-years · > 0 without the best 3 · family-wise p ≤ 0.10 (centred day bootstrap of max t, A and B together) · 2025 and 2026 > 0 · REFUSED Δ > 0 · master Δ ≥ 0 · real Δ without EVAA 11-29 ≥ 0.
PASS B: avg > 0 in 2025 and 2026 · ≥ 3 / 4 halves · > 0 without best 3 · family p ≤ 0.10 · > control · PASS and REFUSED > 0 · real without EVAA 11-29 > 0.
Also reported: what each exit would have made on EVAA 11-29, giants by size (5-day best price), without-best-1, DCR / DD at one size 0.61 and B also at 0.15. A pass = candidate for the operator; anything less = at most an observe line.

## Addendum (operator 2026-12-01: "the expansion of price vs EMAs, EMA 50 and EMA 200, or between them"; before any grid number) — 6 EMA-ribbon exits added to T (23 in all; A 69, B 138)
 1h EMA5 < EMA13 · 1h EMA8 < EMA20 · 1h EMA20–EMA50 gap (%) smaller than 3 closed bars earlier · 1h price-to-EMA50 distance below half of its highest value since the position started · 15m EMA20 < EMA50 · 1h close < EMA13.

## Addendum 2 (before any grid number; inspired by EVAA's EMAs, so EVAA 11-29 is no evidence for it): 2 re-buy triggers, 24 h after the +6 touch (8 in all, B 184)
 STACK15 = first closed 15m bar with EMA20 > EMA50 > EMA200 (15m) that was not stacked at the touch · EXP1H = first closed 1h bar with price > EMA50 > and EMA20 > EMA50 and the EMA20–EMA50 gap wider than 3 bars earlier, not true at the touch.
