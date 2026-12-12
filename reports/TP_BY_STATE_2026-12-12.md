# TP by market state — EXH and DIST (2026-12-12, DECISION_LOG 730)

Operator 12-12: "What if in different market conditions the TP should be different for EXH and DIST?" → "yes run it". Research only — **NO change**.
Script `scripts/TP_BY_STATE_2026-12-12.py` (pre-registration in its docstring, written before any result); cells `reports/TP_BY_STATE_2026-12-12_data/cells.csv` (local, gitignored).

**Prior check:** DL 726 §9 — EXH TP 3–6 × {BTC ≥ 20 % under 30d high · B28 crash state · BTC 1d < EMA50}: nothing. DL 602 — DIST lower TP per entry cohort: failed HOLDOUT. New here: DIST × market state, and EXH × BTC daily trend (EMA50 / EMA200), BTC 7-day return, BTC volatility, breadth.

**Method:** five market states read at entry (last closed BTC day + breadth), each ON and OFF; the TP changes only on that side. EXH TP 3 / 4 / 5 / 6 vs 7, DIST TP 3 … 8 vs Exit B (min(20 × ATR, 10)). 100 cells. Pass = backtest in-side Δ one-sided 95 % day-block lower bound > 0 ∧ ≥ 2 / 3 half-years better ∧ ≥ 8 state episodes (distinct runs of the state that hold fills; S5 = runs of fill days, an upper bound) ∧ B28 not against. Null = BTC state paths shifted in time (episode structure kept); 20 draws, stopped early (0 observed passes, 0 in every draw).
Samples: B28 kept fills on today's filters (EXH 45, DIST 15); backtest EXH 1,830 · DIST 1,493.

## Result: 0 of 100 cells pass (null: 0 in 20 draws)

Best lower TP per state (Δ pts / fill vs today; backtest Δ (95 % low) · episodes · B28 real Δ (N)):

| state | side | EXH best TP | DIST best TP |
|---|---|---|---|
| S1 BTC daily EMA50 < EMA200 | ON | 6 · −0.23 (−0.35) · 1 ep · B28 −0.27 (45) | 8 · −0.06 (−0.29) · 1 ep · B28 +0.12 (15) |
| S1 | OFF | 6 · −0.12 (−0.22) · 2 ep | 8 · −0.02 (−0.17) · 2 ep |
| S2 BTC ≤ −20 % under 30d high (crash) | ON | 5 · −0.38 (−0.83) · 12 ep · B28 −0.60 (45) | 8 · +0.17 (−0.48) · 10 ep, 45 fills · B28 +0.12 (15) |
| S2 | OFF | 6 · −0.15 (−0.23) | 8 · −0.05 (−0.16) |
| S3 BTC 7-day return < 0 | ON | 6 · −0.10 (−0.24) · B28 −0.23 (40) | 8 · +0.12 (−0.10), 4 / 7 halves · B28 +0.12 (15) |
| S3 | OFF | 6 · −0.22 (−0.31) · B28 −0.60 (5) | 8 · −0.14 (−0.27) |
| S4 BTC 14d vol > 180d median | ON | 6 · −0.18 (−0.29) · B28 −0.27 (45) | 8 · +0.02 (−0.18) · B28 +0.12 (15) |
| S4 | OFF | 6 · −0.15 (−0.26) | 8 · −0.09 (−0.24) |
| S5 > 50 % of coins bearish | ON | 6 · −0.26 (−0.38) · B28 −0.60 (10) | 8 · +0.01 (−0.18) · B28 +0.73 (8) |
| S5 | OFF | 6 · −0.12 (−0.21) · B28 −0.18 (35) | 8 · −0.08 (−0.23) · B28 −0.57 (7) |

**DIST at TP 4 in the states B28 lived in (backtest, same states):** S1 ON −0.65 / fill (486 fills, 1 episode) · S2 ON −0.99 (45 fills, 10 episodes, 1 / 2 halves) · S3 ON −0.34 · S4 ON −0.40. B28 real in all of them +0.11 (15 fills; +1.34 before the DL 732 futures-only fix).

## Meaning and verdict

- EXH: every lower TP loses in every state, ON and OFF — the TP 7 runners pay in every kind of market.
- DIST: the (small, corrected) B28 TP 4 result does NOT come back in the same market states in history (bear trend, crash, falling week, high vol all negative at TP 4). The only positive cells are TP 8 (closest to today's 10) at ≤ +0.27 with lower bounds below 0 — noise.
- B28 sits in ONE BTC-state combination (S1 · S2 · S4 ON for every fill; S3 too for DIST) — only S5 (and S3 for EXH) split it — so B28 cannot tell those states apart; the backtest is the only state-level test. S1 has only 1–2 episodes in the whole backtest: a market-wide variable with one episode is one observation (window-units rule), whatever its fill count.
- **No change.** The DIST_TP4_SHADOW (DL 728) and EXH_TP4 / TP5_SHADOW (DL 729) lines keep watching on fresh fills.

**Blind spots:** the DIST backtest's breadth is the share of coins UP over 24 h (bearish share taken as 1 − it; the live stamp is a 5m EMA20 read — horizon differs); TPs ABOVE today's (EXH > 7, DIST > 10) are not in these walks; breadth is unread on 1 DIST backtest fill; EXH backtest is today's filters minus CROWDED_SHORTS; no funding in either walk; B28 real covers one state combination only.
