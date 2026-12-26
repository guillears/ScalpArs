# EXH deep dive — BTC ≤ −30 % under its 30-day high · top traders cutting longs (2026-12-26, research only) — NO FILTER
Pre-registration: EXH_DD30_TOPPOS_2026-12-26_PREREG.md. Today's rules (incl. DL 832 + 838), TP 6, X 0.609, funding in; %/day over calendar days.
Base: backtest 2024-06 → 2026-11 1,202 · 58 % · +1.21 · +0.914 %/d · DD −36.8 | older 2020-09 → 2024-05 781 · 47 % · +0.51 · +0.144 · −44.8 (top traders from 2021-12: 541, 87 % readable) | B28 48 · 60 % · +1.16 · +0.962 · −16.5 | live 6 · 67 % · +2.05 · +1.40 · −2.7.
Parity archive vs recorder (90 fills): median |diff| 0.009 (gate 0.02), zone agreement 84 % (gate 80), corr 0.88 → passes, not tightly: the same 90 fills split +0.90 / +0.18 on the archive, +1.76 / −0.73 on the recorder.

## 1. Top traders cutting longs (F30 ≤ −0.01)
| | zone | rest | skip: %/day | DD |
|---|---|---|---|---|
| backtest | 775 · 58 % · +1.23 | 427 · +1.18 | 0.914 → 0.318 | −36.8 → −23.7 |
| older (2021-12 →) | 230 · 49 % · +0.77 | 241 · +0.51 | 0.211 → 0.108 | −38.0 → −26.4 |
| B28 | 20 · 65 % · +1.57 | 28 · +0.87 | 0.962 → 0.409 | −16.5 → −12.4 |
| live (recorder) | 4 · 50 % · +0.46 | 2 · +5.23 | 1.40 → 1.24 | −2.7 → 0 |
The zone is 64 % of the backtest and equals the rest (t +0.17); no shape in quintiles of the change, relative change, accounts, global or 1 h change. The forward scout gap (−1.57 vs +5.27) is two trades DL 832 now blocks (TOWNS, ZIL).
Pairs (backtest zone avg · older · B28): OI up 1 h +1.32 · +0.74 · +1.34 | OI down −1.20 (27) · +2.06 (6) · +5.87 (1) | coin up 1 h +1.40 · +0.84 · +1.43 | funding ≤ −0.10 % +1.64 · −0.96 (20) · +2.90 (4) | small traders adding +1.38 · +0.57 · +1.89 |
BTC up 4 h +0.92 · −0.55 (28) · +0.13 (10) (rest +1.39 · +0.71 · +1.43); skipping it 0.914 → 0.664. Exhaustive (484 cells): worst p 0.96.

## 2. BTC ≤ −30 % under its 30-day high
Backtest: no trade at −30 (−30…−25 22 · +0.59, −25…−20 21 · +1.11, shallower ≈ +1.2) | older 5 · 80 % · +3.75 | B28 23 on 12 days of one crash · 48 % · −0.12 vs 25 · +2.34, skip 0.962 → 1.048, DD −16.5 → −7.7, p 0.06 | live 1 (BANK −4.3), 1.40 → 1.94.
Wider crash sample (signals before the spot / OI / market gates, 2021-05 → 2022-07, 75 of 82 priced, 31 days): 52 % · +0.78; fresh tops 55 · 53 % · +0.78; 48 of 75 are June 2022.
Pairs (−20 on backtest / older, −30 on B28, −30 crash sample): BTC up 4 h −0.20 (24) · −0.29 (16) · −1.22 (11) · but +1.23 (41) in the crash sample and +0.67 (24) on B28 at −20 | BTC down 4 h +2.17 · +0.97 · +0.89 · +0.23 | funding +1.06 · −1.27 (9) · −0.30 (7) |
market ≤ 38 % bearish −1.11 (19) · +1.46 (22) · −0.90 (14) · +0.59 | top-trader cut +0.68 · −4.88 (6) · −0.51 (9). Luck over the 11 pairs ≥ 0.16. Exhaustive: deep −20 p 0.19, deep −15 p 0.35, B28 −30 p 0.08.

## 3. Correlation
The two filters are unrelated: phi +0.02 (backtest) · +0.09 (older) · −0.05 (B28). B28: both 9 · −0.51, deep only 14 · +0.14, cut only 11 · +3.27, neither 14 · +1.61; backtest (−20): both 30 · +0.68, neither +1.18. Top-trader change moves mainly with itself
(1 h change 0.67, level −0.25, OI −0.25, coin 1 h −0.22). DL 760 (BTC ≤ −20 % ∧ BTC RSI ≥ 60) already blocks the bounce half of the BTC zone.

## 4. Lead checked, not a filter: BTC up in the last 4 h
Zone vs rest +1.08 / +1.40 · +0.05 / +0.75 (p 0.07) · +0.67 / +1.66 · live 3 · +2.06 / +2.04. Same direction in three samples but it still earns; skipping: 0.914 → 0.449, 0.144 → 0.146, 0.962 → 0.702.

## Verdict
No filter. Top-trader cut: nothing on 1,673 readable trades → the DL 771 line is retired (operator). BTC ≤ −30 %: one crash against another → stays on watch (needs ≥ 2 crashes, as frozen in DL 759).
Not covered: 13 % of the older top-trader rows; book / tape before 11-19; backtest at BTC ≤ −30 % does not exist.
