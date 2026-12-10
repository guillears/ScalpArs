# FLATBASE × MARKET_CRASH (DL 693) — PREREG (2026-12-10, written BEFORE any Flatbase × crash-state number was computed)

Research only. No bot / config change. Study script: `scripts/FLATBASE_CRASH_STATE_2026-12-10.py`. Report: `reports/FLATBASE_CRASH_STATE_2026-12-10.md`.

## Prior work (not repeated)
FLATBASE_THEORY 11-27 · DL 649 · DL 652 (FB_CRASH = BTC ≤ −20 % under its 30-day high: rejected by the operator, it cut winners; crash × crowding 2D null) ·
DL 671 / 672 (longer downtrend 1D/2D/3D null; the backtest said a BTC crash is a GOOD Flatbase cell, 43 · 84 % · +2.04) · DL 679 (exits refuted) · DL 692 (B28 80-variable W/L null).
NEW here: the 5-condition MARKET_CRASH state of DL 693 (speed ∧ pressure ∧ bear market ∧ (panic ∨ ETH broad)), which was built for the long sleeves and never read on Flatbase.

## What I already know before computing (stated so nobody over-reads a confirmation)
- DL 652 / 671: in the 545-trade backtest the single-variable "BTC ≤ −20 % off 30d high" zone was BETTER than the rest; the real fills (B28) lost in the 11-21 → 12-02 crash phase.
- DL 693: the multi-variable state is ON ≈ 1.8 % of hours, never in a bull market (BTC daily EMA50 > EMA200). The backtest spans 2024-06 → 2026-11, partly bull.
- I have not looked at which Flatbase fill falls in a crash hour.

## Theory and predicted direction
In a real crash (fast, bear market, disorderly or market-wide) shorts are crowded. A pump on a dead (flat-base) coin in that tape is more likely
short-covering or real buying that does not fade, so the Flatbase short loses.
**Prediction: crash fills have LOWER avg % and LOWER WR than non-crash fills, in real fills (master + B28) and in the backtest.**

## The two reads (no others will be judged)
- **R1 AT_ENTRY:** the crash state on the last 1h bar CLOSED before the entry (exactly DL 693's live read, `services/market_crash.py` rule, study version
  of `scripts/BATCH28_CRASH_MULTI_2026-12-09.py`: CRASH = ① BTC ≥ 5 % under its 24 h high ∧ ② BTC 1h close < 1h EMA50 ∧ ③ BTC daily EMA50 < EMA200
  ∧ (④ BTC 24 h realised vol ≥ 2 × its 720 h median ∨ ⑤ ETH ≥ 5 % under its 24 h high)).
- **R2 RECENT_24H:** crash ON in ANY of the 24 closed 1h bars before the entry.

## Cohorts (today's stack)
- Master: `reports/KEPT_LIST_FLATBASE_2026-11-21.csv` MASTER 17 (stack_pct) + the 3 DL 692 re-admitted higher-high skips (ARK 10-24, LIGHT 10-24, BARD 11-13), re-walked on today's exit → must reproduce 20 · 95 % · +4.19.
- B28: `today_stack.csv` FLATBASE kept 15 + the 3 B28 higher-high skips (ZKC, FLOCK, STABLE; DL 692 priced only their Σ +14.8, assumed +4.93 each) → must reproduce 18 · 61 % · −1.32. The 3 skips are re-walked here as shadows from their 4-h open; if the walk disagrees it is stated.
- Backtest: the 545 kept rows of `reports/FLATBASE_NOPROGRESS_STOP_2026-11-27_data/base.csv` (src BT; exit era = price TP +5 / stop +10 / 72 h; DL 685: today's net-TP + price stop moves the mean +1.14 → +1.15).

## Units and statistics
- Window units: a crash EPISODE = consecutive ON hours merged when gaps ≤ 6 h (DL 693 windows); same-episode fills = ONE observation. Non-crash fills are clustered by entry UTC day.
- Per source and pooled real: N · WR · avg % · Σ for crash vs not; episodes (N, positive); per-pair concentration of the crash-cohort loss.
- Window-clustered bootstrap (10,000, seed 1210) of the crash-cohort mean and of the difference crash − rest.
- Shuffled-label null (10,000): crash / not labels permuted over clusters (episodes and days), statistic = mean(crash) − mean(rest), one-sided (crash worse); the 2 reads reported with a ×2 family correction.

## Locked judgement (the expectancy bar, CLAUDE.md, unchanged)
Block candidate only if the blocked cohort (1×, today's exit) has ALL of: ① WR below the sleeve breakeven WR (|avg loss| / (avg win + |avg loss|) on the kept real fills
master + B28) · ② avg < 0 with ≥ 95 % confidence by the window-clustered bootstrap · ③ ≥ 8 distinct windows, no window / pair ≥ 50 % of the cohort loss · ④ N ≥ 15.
Real fills lead; the backtest is a cross-check (master over backtest). Anything that fails → at most an observe line with the threshold frozen as above (R1 or R2 exactly), never re-fit.
Before → after (blocking the read): DCR-cal at one size 0.2 (X = 0.2 × 0.24375 × 5 of the account per fill, r_d = Σ net % × X / 100 by close day, every calendar day),
max DD, worst day — master per batch, B28, backtest; leave-one-out on the blocked fills. Comparison with FB_CRASH: winners each rule would cut (master / B28 / backtest).
Everything on B28 is in-sample for the crash idea (DL 693 was built on this batch): 30–50 % haircut on any B28 Δ.
