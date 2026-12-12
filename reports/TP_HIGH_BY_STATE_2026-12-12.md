# HIGHER TP by market state — EXH and DIST (2026-12-12, DECISION_LOG 731)

Operator 12-12: "study higher TP for EXH and DIST in each market state". Research only — **NO change**. Closes the DL 730 blind spot.
Script `scripts/TP_HIGH_BY_STATE_2026-12-12.py` (pre-registration in its docstring; same states, sides, pass bar and null as DL 730). Data local, gitignored.

**Prior check:** DL 603 (11-20) — EXH TP 7–10 tie (TP 10 +0.62 vs 7 +0.56 / fill, CI through 0; TP 7 chosen in DL 609 for −72 → −56 % max drawdown and shorter holds) · DIST TP 10 best of 4–10 · HT_MOONSHOT (11-29) — EXH TP 15 / 20 + 48 h: real +2.70 / +3.07 but DESIGN < 0, drawdown −68 / −71 % · TP_RUNNER (DL 636) watches EXH TP runners. New: higher TPs per market state, and DIST above 10.

**Method:** EXH TP 8 / 10 / 12 / 15 / 20 vs 7 · DIST cap 12 / 15 / 20 / 30 vs 10 (TP = min(20 × ATR, cap)); own stop, 24 h, no funding. Walker parity: EXH backtest 99.9 % sign agreement with its own net, DIST 99.8 %, DIST real walk vs booked median |diff| 0.09. B28 = 45 EXH / 15 DIST kept fills. Five states × ON / OFF = 90 cells.

## All fills (reference — no state)

| sleeve · TP | backtest Δ / fill (95 % low) · half-years better | DCR one size today → TP | B28 real Δ / fill |
|---|---|---|---|
| EXH 8 | +0.04 (−0.05) · 3 / 6 | +1.62 → +1.65 | −0.03 |
| EXH 10 | +0.08 (−0.08) · 3 / 6 | +1.62 → +1.65 | +0.63 |
| EXH 12 | +0.15 (−0.04) · 3 / 6 | +1.62 → +1.71 | +0.74 |
| EXH 15 | +0.17 (−0.05) · 3 / 6 | +1.62 → +1.69 | +0.04 |
| EXH 20 | +0.18 (−0.06) · 4 / 6 | +1.62 → +1.67 | +0.32 |
| DIST 12 | −0.04 (−0.17) · 2 / 7 | +0.77 → +0.73 | −1.55 |
| DIST 15 | −0.03 (−0.21) · 2 / 7 | +0.77 → +0.71 | −2.16 |
| DIST 20 | −0.06 (−0.32) · 2 / 7 | +0.77 → +0.66 | −1.16 |
| DIST 30 | −0.18 (−0.46) · 2 / 7 | +0.77 → +0.55 | +0.50 |

## By market state: 1 of 90 cells passes (S1–S4: 1 of 72) — the luck null on S1–S4 expects 1.9 (p95 6; P(≥ 1) 0.74)

Best higher TP per state (backtest Δ (95 % low) · state episodes · half-years · B28 Δ (N)):

| state | side | EXH | DIST |
|---|---|---|---|
| S1 BTC daily EMA50 < EMA200 | ON | 15 · **+0.50 (+0.10)** · **1 episode** · 3 / 3 · B28 +0.04 (45) | 12 · −0.05 (−0.31) · B28 −1.55 (15) |
| S1 | OFF | 8 · +0.04 (−0.07) · 2 ep | 15 · −0.03 (−0.25) |
| S2 BTC ≤ −20 % under 30d high | ON | 10 · +0.39 (−0.26) · 12 ep, 99 fills · B28 +0.63 (45) — TP 8 clears the bootstrap (low +0.01, 3 / 3 halves) but B28 −0.03 | 30 · +0.53 (−1.30) · 45 fills · B28 +0.50 (15) |
| S2 | OFF | 20 · +0.18 (−0.08) | 12 · −0.02 (−0.14) |
| S3 BTC 7-day return < 0 | ON | 15 · +0.32 (−0.04) · 4 / 6 · B28 +0.17 (40) | 12 · −0.17 (−0.40) · B28 −1.55 (15) |
| S3 | OFF | 20 · +0.11 (−0.22) | 15 · +0.17 (−0.05) · 6 / 7 |
| S4 BTC 14d vol > 180d median | ON | 12 · +0.03 (−0.25) · B28 +0.74 (45) | 20 · −0.02 (−0.42) · B28 −1.16 (15) |
| S4 | OFF (calm BTC) | **15 · +0.31 (+0.01) · 32 ep · 4 / 6 → the one pass** | 12 · +0.11 (−0.05) · 4 / 7 |
| S5 > 50 % coins bearish | ON | 12 · +0.27 (−0.07) · B28 −0.87 (10) | 20 · +0.02 (−0.38) · B28 +1.87 (8) |
| S5 | OFF | 20 · +0.19 (−0.11) · 5 / 6 · B28 +0.04 (35) | 12 · +0.06 (−0.09) · B28 −2.02 (7) |

## Meaning and verdict

- **DIST:** a cap above 10 does not help, in any state or overall (all fills −0.03 … −0.18 / fill, 2 / 7 half-years; B28 −1.2 … −2.2 at 12–20). Today's cap 10 stays.
- **EXH:** a higher TP LEANS better everywhere (all fills +0.04 … +0.18 / fill, DCR +1.62 → up to +1.71) but never clears its lower bound overall — the DL 603 "TP 7–10 tie" again. The state cells add nothing beyond luck: 1 pass vs 1.9 expected by luck. The single pass (calm BTC, TP 15, lower bound +0.01) sits at the edge of the bar; the strongest-looking cell (BTC daily downtrend, TP 15, +0.50) is ONE market episode (2026's bear) — one observation under the window-units rule.
- The EXH higher-TP question is a risk question already decided in DL 609 (TP 10 → 7 for the drawdown and shorter holds); the walk carries no funding and longer holds pay more. **No change.** EXH TP runners keep being watched by TP_RUNNER (DL 636); a cap change would need a fresh EXH TP grid with drawdown and funding, at the next batch review if the operator wants it.

**Re-run 12-12 after the DL 732 futures-only tick fix:** every number above unchanged (spot ticks moved early touches in the first 5 min; none of them changed a higher-TP or stop outcome here).

**Blind spots:** no funding; 24 h hold kept (a higher TP with a longer hold is HT_MOONSHOT's question); max drawdown per cell not computed; EXH backtest = today's filters − CROWDED_SHORTS; B28 covers one BTC-state combination.
