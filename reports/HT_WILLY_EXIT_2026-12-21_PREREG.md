# HT_WILLY_EXIT — WILLY's exit on WILLY_HT fills, master + current batch first (PREREG, written 2026-12-21 before any number)

Operator 12-21 (after EDEN HT −3.65 %): "re evaluate Willy exit on HT trades please, in all master and current batch trades first".

## Prior (not repeated)
| what | where | verdict |
|---|---|---|
| HT ran WILLY's exit (V2b target, late TP, 90 min) until 11-18 | DL 587 | switched by the operator to its own TP (+5) on HT_TP6_WL (real HT 73 % reach +6, GAVE_BACK the largest loss) |
| TP at the spike high on HT | DL 608 (12 master fills) | −1.03 %/fill vs TP +6 → rejected |
| HT exit grid TP × stop × hold | DL 600 | 0 cells on both halves |
| WILLY runner (trail past the target) | DL 541 | WILLY only, never priced on HT |
**New here:** WILLY's COMPLETE exit of today (V2b target + late TP + 90-min cap + runner) on today's 45 kept HT fills, 32 of them batch fills since 11-18
that were never priced on it.

## Theory
WILLY's exit assumes the bounce after the first red bar returns toward the spike high and is sold quickly (target = spike high − 1 %, at least +1.25);
a stalled trade is sold at +0.25 from minute 30, and nothing is held past 90 min. HT buys the same red bar but in setups that run further (HT reaches +6
73 % of the time, DL 587). Expected: WILLY's exit cuts HT winners from +6 to +1.25…+3 and saves the give-backs (EDEN, OUSDT) and some slow bleeds.
The sign is decided by the win rate: HT today needs ≈ 40 % (4 / 10) to break even; WILLY's exit needs much more (≈ 75 % at +1.25 / −4).

## Exit walked (1m futures bars from the entry minute; booked entry price; net-exact both exits)
net at a taker exit = price move − 0.05 (in) − 0.05 (out) − 0.10 slip; at a resting maker limit = price move − 0.05 − 0.02. Same bar target + stop = stop.
- **TODAY (HT):** TP +6 net (maker), stop −4 net, 24 h.
- **W_FULL (WILLY today):** target T = max(+1.25, min(+8, net at spike high × 0.99, maker)); stop −4 net; from minute 30 the take profit is +0.25 net
  (if the price is already above it at minute 30 → sold at that bar's open, taker); 90-min cap (close of minute 89, taker). Runner (DL 541) on
  coins whose 1h EMA20 < EMA200 at entry: no resting TP; once the high reaches T − 0.03 the trail arms: line = max(peak − 2 × ATR %, +0.10, −4),
  checked on the next bars' lows (low before high), sold at the line − 0.10 slip; no late TP once armed; 90-min cap stays.
- **Components (shown, decide nothing):** W_NORUN (W_FULL without the runner) · W_TARGET (T + stop −4 + 24 h; no late TP, no cap).

## Cohort
`HT_LOSERS_CROWD2D_2026-12-20.cohort()` on the 12-21 export: master 13 + batch 32 (incl. EDEN 12-21) — today's stack (crash-kept + post-12-10 fills).
EDEN shown with and without.

## Read (operator bar for an exit switch on real fills; backtest is the NEXT step, not run here)
Per block (master · batch · both): N · WR · %/fill · Σ · Δ vs TODAY · saved / cut counts · DCR %/day at one size (0.75 × 0.24375 × 8) · max DD · worst day ·
leave-one-out range of Δ. **W_FULL is a CANDIDATE for the backtest step only if Δ > 0 in master AND batch AND without the best fill of each;**
else NO CHANGE (and no backtest needed).
