# EXH and the direction of the market's bearish share — pre-registration, 2026-12-28 (research only; written before any number below)
Operator: "analise the filter of EXH Bear 80 … the filter trades results" · "test … if the bear is increasing towards 80, or its decreasing (i think the HOLO Short was triggered on bear decreasing market, so market getting back to bullish)".
Prior: DL 643 (> 65 % bearish, rising vs falling over 60 min: +0.48 vs +0.83, older TP 7, before today's filters: no split) · DL 650 / 694 / 752 (BEAR80 kept). New: today's exit and filters, several look-backs, the turn from a recent peak, the > 80 % zone split by direction, B28 + live.
- Bearish share = the bot's own (top-50 coins, 5m EMA20 down > 0.02 % over 3 bars), last closed 5m bar, rebuilt; live since 12-14 also from the bot's log.
- **Theory:** a pump-fade short loses its tailwind when the market is turning up → falling share = worse. Direction expected: FALLING worse than RISING.
- **Part A, BEAR80:** the signals only this filter blocks, at today's exit: per period, B28, live; account before → after.
- **Part B, direction (kept EXH trades):** change over 30 / 60 / 120 / 240 min: falling ≤ −5, flat, rising ≥ +5 points. PRIMARY = 60 min. TURN = the share is ≥ 10 points under its highest of the last 2 h (neighbours 5 / 15 / 20), overall and with that high ≥ 65 (HOLO's shape: 78.7 → 70.2).
- **Part C:** share 60-80 and rising vs falling; > 80 rising vs falling.
- **Pass (a block):** blocked mean < 0 with P ≥ 0.95 (day blocks), below the rest in both 2020-24 and 2025-26, neighbours agree, family luck (shuffled by day) < 0.10, B28 + live not against. A split that only lowers a positive average is reported, not a filter.

## Addendum 1 (operator, same day, after Part B was read): "we entered when market was moving from bearish to neutral or bullish"
- Sharper form: the bearish share was > 80 % in the last 1 / 2 / 3 / 4 h (sampled every 15 min) and is ≤ 80 now ("coming off the extreme"). Neighbours: high > 70 / 75 / 85 / 90; now < 80 / 75 / 70 / 60 / 50; fall from the high ≥ 10 / 20 / 30 / 40. Same pass rules, all cells counted in the luck test. HOLO: high 93.8, now 70.2.

## Addendum 2 (operator): "maybe without the EXH 80 filter, it would have entered before" · "EXH 80 is not the right filter, but yes the direction"
- A: does the same coin enter later (≤ 12 h) after a BEAR80 block, and which entry is better. B: replacements for BEAR80, EXH and whole account: OFF · today · block > 80 only when rising · block > 80 only when falling · no level, block when coming off > 80 (2 h) · both "falling" blocks together. Rising / falling = change over 30 and 60 min (±5) and distance from the 2 h high.

## Addendum 3 (operator): "Direction + Strength? like adx or any btc variable that might indicate a reversal of the bearish scenario ?"
- Prior: BTC 24 h drop (DL 769), BTC −20 / −30 % under its 30 d high ∧ up 4 h (840 / 841), BTC 1h ADX on EXH (nothing, 849), BTC rally (865 armed) — all on EVERY EXH trade. New: BTC strength INSIDE "bearish share is easing".
- **Theory:** easing alone is a pause; a REVERSAL needs BTC buyers in control with strength: +DI over −DI ∧ ADX rising, RSI recovering, back above EMA20, broken 1 h / 4 h high, a rebound from the low that is large for its ATR. Then alts bounce and the pump-fade short is squeezed → these trades should lose.
- Groups: OFF80 (> 80 in the last 2 h, ≤ 80 now) = primary · FALL60 (≤ −5 over 60 min) · ALL kept.
- **Theory table:** 13 fixed reversal signs × BTC 5m / 15m / 1h (closed bars), 0 fitted cuts: DI up · DI up ∧ ADX rising · DI up ∧ ADX ≥ 20 · ≥ 25 · RSI ≥ 50 · RSI up ≥ 10 from its 8-bar low · above EMA20 · above EMA20 ∧ it rises · EMA13 > EMA50 · above the high of the prior 12 bars · rebound ≥ 1 / 2 ATR from the 24-bar low · DI turned up in the last 6 bars.
- **Exhaustive:** every BTC variable (3 timeframes + breadth), 5 quantile cuts × 2 sides, and every pair of variables at terciles, inside OFF80 and FALL60. Null = outcomes shuffled by whole day.
- **Pass:** as before (blocked mean < 0 with P ≥ 0.95, worse than the rest and negative-or-flat in all three periods, neighbours, family luck < 0.10, account better), then B28 + live.

## Addendum 4 — candidate frozen in ROUND numbers before the checks below
- Data fix first: the old BTC file had no bars 2023-06 → 2024-05 (filled flat); the first two runs of Addendum 3 are void. The null now shuffles days inside each period.
- **REVERSAL = bearish share down ≥ 5 points in 60 min ∧ BTC up ≥ 0.25 % over the last 4 closed 1h bars ∧ BTC 1h ATR(14) ≥ 0.75 % of price** → no EXH short.
- Neighbours: share fall 0 / 5 / 10 / 15 / 20 · 30 / 60 / 120 min; BTC 4 h ≥ 0 / 0.25 / 0.5 / 1; ATR ≥ 0.5 / 0.6 / 0.7 / 0.8 / 1.0; 15m ATR version. Each part removed in turn. The same state while the share is NOT falling. Overlap with EXH_RALLY (865). Distinct days / episodes, coins, leave-one-out. Account, B28, live. Then signals other filters already refused (extra line only).
