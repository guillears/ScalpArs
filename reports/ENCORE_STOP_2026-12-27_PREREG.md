# ENCORE loss side: stop width, ATR stop, EMA exits, "point of no return" — pre-registered 2026-12-27, before computing
Operator: "is ok fix at -10% ? or should be related with EMAs maybe ? Maybe there was already a point of no return, and we waited until -10% ?" (after SKYAI 12-26, best +1.4, −10.2)
Prior: ≈ 65 exits (DL 677 / 681 / 689 / 776 / 777 / 781 / 801), all on the profit side or time stops (T1_0 … T4_0 fail). Never tested on the live rule: fixed stop width, stop in ATR, EMA exits while losing.
Theory for: the re-buy bets that the pump continues; losing the short-term average says it did not. Theory against: these coins swing 5-6 % an hour, so a near stop or an EMA cross sells ordinary noise, and a few giants pay for everything.
Set: today's ENCORE backtest rows (≥ $130M, CHURN and crash guard out, one per coin), 1m path, today's trail + buyers-fade + 120 h unchanged; only the loss side changes.
Cells: fixed −5 −6 −7 −8 −12 −15 · stop = 1 / 1.5 / 2 / 3 × ATR(1h) at entry (3 … 15 %) · sell while below entry when a 15m close is under its EMA20 / EMA50, 15m EMA20 < EMA50, a 1h close is under its EMA20 / EMA50 (−10 kept behind).
Pass: average better than today in 2021-24, 2025 and 2026, still better without the best 3 improvements in 2025-26 and 2021-24, giants ≥ +30 kept ≥ 90 %. 15 cells → one lucky pass is possible; B28 + live real fills shown beside.
Description: of trades that first touch −3 / −5 / −7 / −8 / −9 before ever being +5, how many still end positive, and the average end against selling there.

## Addendum 1 — robustness of the one cell that passed (1h close < EMA20 while losing), written before computing
EMA length 8 / 10 / 13 / 15 / 20 / 25 / 30 / 40 / 50 on 1h; the same EMA20 on 30m and 2h; sale one minute and five minutes later; the sale only when the loss is ≥ 1 % / 2 % / 3 %; the condition without "while losing". Day-bootstrap P(Δ ≤ 0) per era. Placebo: sell at a RANDOM losing hourly close with the same number of sales (200 draws).
