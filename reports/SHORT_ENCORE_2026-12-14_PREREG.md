# SHORT_ENCORE — re-short after a DIST / EXH take profit when the fall keeps going — PRE-REGISTRATION (written 2026-12-14, BEFORE any outcome was computed)

Operator 12-14 (MIRA DIST +9.96 % in 70 s, the coin then fell ≈ −27 %): "in EXH and DIST we studied a trailing instead of fix TP?" → "something similar to
encore maybe?" → "yes pre-register and run it, theory first". Research only, no bot change.

## Prior-study check
Trailing / holding past the TP — refuted or negative: DL 645 (DIST early ATR trail, 0 / 7 half-years), DL 752 (DIST trail arm 4 / 2 %, −0.59, ticks),
DL 636 (TP runner HT / EXH / DIST: no TP-time signal; DIST ≈ 0 HOLDOUT), DL 647 (EXH runner + floor), DL 731 (higher TP caps: 1 / 90 = luck), DL 637
(Route B hold signal: none); forward runner lines (scout_tp_runner_636, 12-14): EXH Σ −12.7 (20 hits), EXH+F6 Σ −18.8, HT Σ −14.3. Re-shorting after a
LOSING EXH trade ≤ 24 h: no edge (DL 655). NEW: a SEPARATE trade that opens only after the TP was banked AND the fall has CONFIRMED (the ENCORE_LONG
design, DL 677, mirrored) — the winner is never touched; never tested on the short side.

## Theory
ENCORE_LONG works because a coin that keeps running well past HT's TP is in a different state (a true breakout with trapped shorts / momentum
buyers). The mirror: a coin that keeps falling well past a DIST / EXH TP is in a true breakdown (distribution done, longs capitulating) — the move
after the confirmation is fat-tailed, so a wide trail with a fixed stop catches the MIRA-type collapses; the TP-then-bounce trades never trigger it.

## Rule (frozen; the ENCORE_LONG structure, mirrored; mechanical constants kept as in services/encore.py)
① setup = a DIST or EXH fill (today's stack, today's exit) that closed AT its TAKE PROFIT (TP touch, 0.05 % through) · ② trigger = the first finished
5m candle ≥ 5 min and ≤ 24 h after the TP touch that closes ≤ entry × (1 − (TP + **4**) / 100), TP = the setup's own TP % (DIST ≈ 10 → −14 %, EXH ≈ 7
→ −11 %) — one try per setup · ③ the coin's last 24 h quote volume ≥ **$20M** (the DIST / EXH floor) · ④ SHORT at the next 1m open (taker 0.05 + 0.10
slip), stop **+10 % net**, trail = best (lowest) price + **5 × ATR(1h)** (mean true range of the last 14 closed hours, refreshed hourly), max hold
**5 days** (120 h), exit taker + 0.10 slip; real funding where the source has it, else stated. One SHORT_ENCORE position per coin.
Variants (the whole family, 4): **main** (+4, 5 × ATR, $20M) · trail **3 × ATR** · trigger **+2** · volume floor **$130M** (ENCORE_LONG's). ENCORE's
CHURN skip and its buyers-fade exit are NOT carried over (they were found on longs; testing them here would be a second family).

## Data and cohorts (backtest decides; real fills shown)
DIST: the 1,493 kept backtest fills (reports/TP4_EXH_DIST_2026-12-12_data/dist_backtest.csv; TP touches via the DL 752 walker data,
reports/DIST_EXIT_PARITY_2026-12-14_data) · EXH: the 1,672 kept fills (reports/B29_EXH_WL_2026-12-11_data/bt_tp_state.csv + the THEORY6 data folders
for TP touch times). Paths: futures 1m / 5m / 1h after the TP touch for ≤ 24 h + 120 h (local caches first; fapi within the weight budget).
DESIGN = DIST < 2025-07-01 / EXH < 2025-07-01, HOLDOUT after. Real: B30 batch DIST / EXH TP fills (11-18 → 12-14, today's stack) incl. MIRA 12-14,
in-sample (it motivated the study), shown per fill-set, never deciding.

## Pass bar (a NEW SLEEVE — ENCORE's own standard and the CLAUDE.md gates)
Per sleeve (DIST-ENCORE, EXH-ENCORE), main variant decides, the others shown (Bonferroni over 4 → two-sided 98.75 % CI):
① backtest avg net > 0 with the day-block 98.75 % CI above 0 · ② positive in DESIGN AND HOLDOUT · ③ better than 0 in ≥ 4 / 7 (DIST) or ≥ 4 / 6 (EXH)
half-years · ④ positive WITHOUT its best 3 trades (ENCORE's fat-tail check) · ⑤ one-size DCR of the parent sleeve + the encore (X = 0.5 × 0.24375 × 5)
higher than the parent alone, max DD not worse by more than 2 points · ⑥ ≥ 30 trades on ≥ 15 distinct days. Reported: N · WR · avg · total %, best 3
share, longest losing streak, hold time, funding paid, overlap with the parent / other sleeves. A pass = OBSERVE line first (OBSERVE-FIRST rule:
forward real setups priced, frozen read at 30 forward triggers), 30–50 % haircut, the operator decides any sleeve build.
