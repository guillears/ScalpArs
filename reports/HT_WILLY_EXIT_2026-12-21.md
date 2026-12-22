# HT_WILLY_EXIT 2026-12-21 — WILLY's exit on WILLY_HT fills (master + current batch) → NO CHANGE

Pre-registration: reports/HT_WILLY_EXIT_2026-12-21_PREREG.md · script scripts/HT_WILLY_EXIT_2026-12-21.py · raw reports/HT_WILLY_EXIT_2026-12-21_raw.md.

## Question
Operator 12-21, after EDEN HT −3.65 %: "re evaluate Willy exit on HT trades please, in all master and current batch trades first".

## Prior (disclosed in the PREREG)
HT ran WILLY's exit until DL 587 (11-18) · DL 608 TP at the spike high on 12 master fills −1.03 %/fill · DL 600 exit grid · the DL 541 runner was never
priced on HT. New: WILLY's complete exit of today on today's 45 kept HT fills (master 13 + batch 32 incl. EDEN).

## Method
1m futures bars from the entry minute, booked entry price, net-exact for both exits (taker 0.05 + 0.05 + 0.10 slip; maker 0.05 + 0.02).
TODAY = TP +6 / stop −4 / 24 h. W_FULL = target max(+1.25, min(+8, net at spike high × 0.99)) · stop −4 · +0.25 from minute 30 · 90-min cap ·
runner (2 × ATR trail, +0.10 floor) on coins with 1h EMA20 < EMA200 (18 of 45). Components W_NORUN and W_TARGET shown.
Parity: today's walk vs booked — same sign 45 / 45, mean gap −0.07 %/fill.

## Result (one size 0.75 × 0.24375 × 8)

| block | exit | N · WR · %/fill | Δ vs today | Δ w/o best 1 | stops saved / TPs cut | DCR %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|---|
| master | TODAY | 13 · 85 % · +4.45 | – | – | – | +5.42 | 0.0 | 0.0 |
| master | W_FULL | 13 · 54 % · +1.78 | −2.67 | −3.29 | 1 / 9 | +2.18 | 0.0 | 0.0 |
| batch | TODAY | 32 · 59 % · +1.90 | – | – | – | +2.37 | −16.9 | −6.0 |
| batch | W_FULL | 32 · 69 % · +1.00 | −0.90 | −1.13 | 9 / 17 | +1.31 | −11.6 | −6.0 |
| batch w/o EDEN | W_FULL vs TODAY | 31 | −1.06 | −1.31 | 8 / 17 | +2.64 → +1.35 | −11.6 → −11.6 | −6.0 |
| both | TODAY | 45 · 67 % · +2.63 | – | – | – | +3.04 | −16.9 | −6.0 |
| both | W_FULL | 45 · 64 % · +1.22 | −1.41 | −1.59 | 10 / 26 | +1.45 | −11.6 | −6.0 |
| both | W_NORUN | 45 · 89 % · +1.45 | −1.19 | −1.36 | 10 / 26 | +1.73 | −11.6 | −6.0 |
| both | W_TARGET (no late TP, no cap) | 45 · 89 % · +1.75 | −0.88 | −1.05 | 10 / 25 | +2.08 | −11.6 | −6.0 |

(W_FULL's WR is lower than W_NORUN's because the runner books its +0.10 floor as ≈ 0.00 after slippage.)

Leave-one-out Δ (W_FULL): master −3.29 … −2.39, batch −1.13 … −0.74 — no single fill changes the sign.

**Where it comes from:** today's 15 stops average −4.10 → −0.87 under WILLY's exit (10 saved, +48 pts); today's 30 TP winners average +6.00 → +2.26
(26 cut, −112 pts). WILLY's target sits at the +1.25 floor on 25 of 45 fills (HT buys 1–2 % under the spike high).
EDEN: −4.10 → 0.00 (target +1.25 reached 06:37, runner trail sold at its floor).

## Meaning
WILLY's exit does what the operator hoped on the losers — the batch's max drawdown falls −16.9 → −11.6 — but HT's edge is the +6 winners, and
WILLY's exit sells two thirds of them at +1.25 … +3. It loses in master and batch, with and without EDEN, and with or without each component.
The milder W_TARGET (spike-high target only) still loses −0.88 %/fill.

## Verdict
NO CHANGE (pre-registered bar: Δ > 0 and w/o best 1 > 0 in master AND batch — both FAIL; backtest step not needed). No observe line.
