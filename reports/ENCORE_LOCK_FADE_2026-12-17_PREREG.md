# ENCORE — an earlier profit lock, and why the buyers-fade exit arms only at +30 % (PRE-REGISTRATION, 2026-12-17)

Written before any number of the new cells is computed. Research only — verdicts: CANDIDATE (operator decides, then an observe line on live
fills before any arm) or NO CHANGE.

**Operator:** INITUSDT ENCORE 12-17 at +4.5 %, best +5.35 %, badge `🛑 −10` — "this is OK? there is no TP active?" → "study ENCORE earlier
profit lock, theory first" · "in the same study, study why the activation of the buyers-fade is only at +30 %".

## Prior (not repeated)
- DL 677 (ENCORE_OOS Addendum 2): 13 exhaustion signals × arming {0, 30, 100} % + give-back / tighten / ratchet / 3 × ATR locks (all from
  ≥ +30 %) → cvd_div@30 the frozen pick (confirmed 2021–24 +0.53, p 0.05); DL 689 armed it on top of 5 × ATR.
- DL 681 (Addendum 5 / 6): locks armed at best ≥ +10 / 15 / 20 / 30 → floor −5 / 0 / +5 (11 cells): none passes as an edge; +15 → +5 as a risk
  rule rests on one re-buy (FHE) in 2025–26 → ENCORE_LOCK observe line (no exit change).
- DL 689 (ENCORE_TRAIL): a line that never falls (RATCHET) and the entry ATR (FROZEN) both fail.
**New here:** ① locks armed BELOW +10 % (the INIT situation: a small gain that can round-trip to −10) · ② the buyers-fade exit armed at
+10 / +15 / +20 instead of +30 (its arming level was chosen among 0 / 30 / 100 only).

## Theory
① **Early lock.** ENCORE buys a coin that has already run (HT's +6, then +10 more). 5 × ATR(1h) on such coins sits 20–30 % under the best
price, so for small gains only the −10 stop protects. A lock at breakeven after +X would save the trades that rise a little and then fail —
46 % of 2025–26 losers had run ≥ +10 first (DL 681) and more ran a few %. The cost: ENCORE's edge lives in rare giants (≥ +100 % once per
~4 months); a coin that dips back to the entry and THEN runs would be cut early. Prediction: a low lock lifts WR and lowers drawdown but
costs average P&L, because the giants often retest the entry. A lock passes only if it does NOT lose average return.
② **Fade threshold.** The buyers-fade exit sells when the run's own buying dries up near a fresh high. Below +30 % the coin is still close to
its re-buy level, where fades are common and continuation follows (noise); at +30 % a fade more often marks the top. Prediction: arming at
+10 / +15 / +20 fires more often and cuts runs that would have continued → worse than +30. A lower arm passes only if it beats +30.

## Cells (frozen)
- ① EARLY LOCK on top of today's exit (5 × ATR trail · −10 net stop · buyers-fade@30 · 5 days): once the best price of an EARLIER minute is
  ≥ +X % over the entry, the stop moves to a net floor F: X ∈ {3, 5, 7} × F ∈ {−3, 0} → 6 cells.
- ② FADE ARM: today's exit with the buyers-fade gate at +G instead of +30: G ∈ {10, 15, 20} → 3 cells. (+30 = today = the reference.)

## Data and booking
The DL 689 / ENCORE_CRASH 1m machinery: reports/ENCORE_CRASH_2026-12-09_data (enc_{DEV,OOS}_B.pkl, ≥ $130M UP10 re-buys; DEV = 2025–26,
OOS = 2021–24), ENCORE_EXIT_2026-12-01 run() logic (A5 line, cvd_div signal on 15m closes, next-1m-open sale, fees 0.05 / slip 0.1, funding);
CHURN skip (taker24h ≤ 0.503 ∧ vol24_7d > 1.613) and R ≥ 1 as the live rule; one position per coin under EACH exit. Parity first: today's exit
(cvd_div@30 on A5) must reproduce enc_walk.pkl's FADE column (max |Δ| < 0.01).

## Pass (per cell, ALL)
Paired Δ vs today per trade (winsorised ± 100): > 0 in 2025 AND 2026 (DEV) AND 2021–24 (OOS) · each > 0 without its 3 best Δ · OOS centred
day-bootstrap max over the 9 cells p ≤ 0.10. Shown beside (never deciding): WR, avg, w/o best 3, DCR / max DD / worst day / losing streak at
0.5 × 5×, giants cut (trades ≥ +100 % today that a cell sells below +30), the real ENCORE fills.
Fail → NO CHANGE (the INIT situation is the price of the giants). A lone cell between failing neighbours = luck.
