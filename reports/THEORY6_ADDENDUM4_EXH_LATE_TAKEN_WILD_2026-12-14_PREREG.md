# Addendum 4 to THEORY6 — ⑫ ⑬ ⑭ EXH entry: late signal · move already taken · stop inside the noise — PRE-REGISTRATION (written 2026-12-14, BEFORE any outcome)

Operator 12-14 (MIRAUSDT: EXH 15:15 stopped −5.9 % in 5 min → DIST 16:00 +9.96 % in 70 s → EXH 16:15 opened 35 % below the high after a −24 % 15m bar):
"it doesn't make theoretical sense … it for sure will close at loss" · "we did EXH (bad), DIST (good), EXH (opened)" · "yes pre-register them".
Research only. Common rules = THEORY6 §1 (cohorts, futures only, totals + one-size DCR X = 0.609, day-block bootstrap seed 14, ENTRY-FILTER pass bar =
the CLAUDE.md expectancy bar on the blocked cohort + same sign DESIGN / HOLDOUT + worse in ≥ 2 / 3 of half-years with ≥ 10 zone fills; a worse-but-
profitable zone = size information only; filter zone = pre-arm real fills + post-arm refusals, DL 752 rule). Run at the next full review. MIRA 12-14
(both EXH fills) = IN-SAMPLE, shown, never deciding; fresh evidence = fills after this file's commit.

## Prior-study check
DL 596 after-drop line (1 h return −10 … −5 %, frozen; −10 … −15 % won in its study → a 24 % bar was left open on purpose) · DL 655 re-short after a LOSING
EXH ≤ 24 h: no edge (504 · +0.78 vs +0.85) → no cooldown study here · DL 739 E1 near the 24 h high (worse in backtest) · DL 747 E2 (small run-up under an
old high — the opposite case) · ATR as a single variable in the W/L screens (DL 735, 752): no separator. NEW: the signal BAR itself being the crash,
cross-sleeve "move already taken" on the same coin, and the stop CAP vs the coin's ATR (a ratio, not ATR alone).

## Theory
EXH shorts a pump whose 15m RSI falls back below 70 — "the pump ran out of steam". The edge is the slow fade that follows. If the RSI cross happens
BECAUSE the signal bar itself was a crash, the fade is already done (DIST's distribution candle took it) and a bounce is due; if another sleeve just
banked the move on that coin, the same holds; if the coin's volatility is so large that the capped 6 % stop is well under one ATR, the stop sits inside
the coin's normal swing and is hit by noise.

## Zones (round, fixed)
- **⑫ LATE SIGNAL** — zone = the signal 15m bar's own return (close ÷ open − 1) ≤ **−15 %** OR the entry price ≤ **−25 %** below the 24 h high (max high of
  the 288 closed 5m bars before the signal). Sensitivity (reported, not decisive): bar ≤ −10 % · high ≤ −20 %.
- **⑬ MOVE ALREADY TAKEN** — zone = an EXH signal within **60 min** after a DIST or EXH TAKE PROFIT on the same coin (backtest: the kept DIST 1,493 / EXH
  1,672 fills' TP times; real: the orders' close times). Sensitivity: 120 min.
- **⑭ STOP INSIDE THE NOISE** — zone = the fill's stop distance ÷ its 15m ATR % (the EXH stamp atr_pct) < **0.75** (the stop is min(1.5 × ATR, 6 %) → this
  is the 6 % cap binding on a coin with ATR > 8 %). Sensitivity: < 1.0.
Three hypotheses → Bonferroni (two-sided 98.33 % day-block CI per test). Each judged alone, then the joint check (a fill in ≥ 2 zones counted once
in a union row, reported).

## Data
EXH backtest: the 1,672 kept fills (THEORY6 / DL 747 cohort; bt_tp_state.csv w7 = today's TP 7 exit) — signal bar OHLC and the 24 h high from futures 5m /
15m (local caches first), atr_pct / sl from the B28 kept pickle (reports/BATCH28_REVIEW_2026-12-09_data/exh_crowded_2d.pkl). Real: every EXH fill
11-18 → latest export on today's stack (+ the zone's pre-arm logic is n/a: none of these is an armed filter). Report: blocked cohort N · WR · avg ·
days · episodes, DESIGN / HOLDOUT, half-years, before → after (block the zone) total % / DCR / max DD / worst day, batch first then backtest.
