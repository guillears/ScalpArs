# WILLY runner re-checked on real ticks (2026-12-22) → the DIST flaw is NOT here; the edge itself stays UNPROVEN

PREREG _PREREG.md · script scripts/WILLY_RUNNER_TICKS_2026-12-22.py · tables _raw.md. Ticks for 145 / 145 fills (127 backtest, 10 master, 8 live). Live booked vs tick model: median gap 0.11, mean −0.05; ATR rebuilt = stamp.

- **1m vs ticks (backtest runner coins):** +0.31 (1m file) vs +0.42 % / fill. Trail exits are equal (3.09 vs 3.11); the gap is mostly stop fills. The runner's level was not flattered (no 1m Δ vs the plain exit was computed). Why DIST differed: its line sat 1 × ATR under a peak armed at +0.4; WILLY arms at the target (≥ +1.25) with a +0.10 floor, and 80 % of its backtest trail exits come more than a minute after arming.
- **Runner vs plain target:** backtest Σ +79.8 pts (−0.21 → +0.42 / fill), 3 / 4 half-years, bootstrap 0.92, +4.7 without the best 3; real 18 fills Σ +49.7 (+1.09 → +3.85), +29.3 without the best one, +0.5 without the best 3, bootstrap 0.97.
- **Rule:** CONFIRMED needs backtest bootstrap ≥ 0.95 → missed (0.92). REFUTED not met. → **UNPROVEN**, the DL 541 gate (10 runner fills) decides.
- **Concentration (post-hoc):** of 70 armed backtest trades 22 gain (+7.2 avg), 48 give up part of the target (−1.6 avg). 12 backtest fills are also real fills: without them Σ +36.2, −29.6 without the best 3. Before 2026-10-08 (WILLY's go-live): 111 fills, Σ +8.1, −34.4 without the best 3.
- **Sleeve (514 fills, 0.75 × 5×):** plain −0.117 %/day · DD −74 % → runner −0.031 %/day · DD −73 %. WILLY's backtest is about breakeven either way.
- **Live gate note:** on ticks ONE 11-15 would have filled the plain +1.25 limit (the scout's 1m read says late TP) → 6 of 10 runner fills, live booked − plain Σ +7.7, not 5 and +8.8.
- **Deep review (pre-commit) corrected two errors of the first run:** 3 kept master fills between the DL 541 snapshot and its deploy were missing (H, BARD, BULLA), and the plain exit booked exactly +0.25 when price was already above it at minute 30 (the engine sells at market; 2 backtest rows). First-run numbers were backtest +85.3 / +10.2, real 15 fills +39.6 / −9.6.
