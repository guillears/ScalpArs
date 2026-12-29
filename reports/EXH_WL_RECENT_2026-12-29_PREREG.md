# EXH winners vs losers: B28 + live, checked on the backtest (pre-registered 2026-12-29)
Study record, research only. Written before any outcome was split. Ask (operator): use the live batch and B28 to find what separates EXH winners from losers.

## Prior work, not repeated
Backtest scans of the coin / BTC / breadth variables: DL 739, 757–760, 771, 836, 837, 840, 841, 861, 867. They gave today's filters (BEAR80, CROWDED, E2, DD_BTCRSI, OLD_TOP 832, SQUEEZE 838, RALLY 865, REVERSAL 868). NEW: ① B28 and live pooled with ALL of today's filters applied, live to 12-29 · ② recent trades lead, the backtest checks · ③ shape-of-the-pump variables from DL 870 (flat base, how far above it, pump age and size), never read as EXH entry variables beyond one split · ④ how losers lose, recent vs backtest.

## Theory
EXH shorts a pump whose 15m push ran out. It wins when the push was the last one: buyers used up, price far above where holders bought, nothing in the market lifting it. It loses when it was only a pause: young pump, volume still arriving, small pullback, strong trend on 1h, or a market turning up.

## Samples
R = EXH kept by today's filters, B28 (11-18 → 12-20, today's exit) + live (12-22 → 12-29). BT = the backtest's kept EXH, 2020-09 → 2026-11.

## Reads
1. Decomposition: losers by best price reached (< 1 %, 1–3 %, ≥ 3 %), R vs BT.
2. Scan on R: every numeric entry stamp covered ≥ 80 % and every rebuilt variable; 1D at 20 / 33 / 50 / 67 / 80 %, 2D every pair at 33 / 67 %. Loser side ≥ 8 trades (1D) or ≥ 8 (2D). Null: outcomes shuffled, max statistic.
3. Every rebuilt cell is read on BT at the SAME cut, no refit. Count how many of the top recent cells hold on BT against the same count under shuffled recent outcomes.
4. Joint score = the weaker of the two z values (R, BT); its own shuffled null (both shuffled, BT by day).
## Candidate for a filter
Skipped trades negative on average in R and in BT, and in ≥ 2 of the 3 backtest periods; ≥ 15 on ≥ 8 days in BT; joint luck p ≤ 0.10; neighbours agree; whole account not worse in either period. Otherwise reported as "no separator" or a watch lead, with what could not be tested.

## Addendum 1 — operator: "You are not focusing on the theory of what's the trade about" (frozen before computing; the blind scan above was already read)
**The trade.** EXH shorts a pump whose BUYERS have run out. It wins if the last push was the last one and the late buyers are now trapped; it loses if the turn was only a pause and a new push comes. So measure the pushes themselves.
**Already tested, not repeated:** position under old highs, share given back of the whole rise, prior run, pump size, pressing on the top (EXH_STRUCTURE 12-24) · age of the high (OLD_TOP, E2) · late signal, stop in the noise (DL 757) · funding, squeeze (758, 838) · market appetite for pumps (12-14) · order book and tape (771, 40 days only). **New: push against push, pump VWAP, what paid for the last push (taker buying, open interest, crowd), the leg's support.**
Definitions, closed candles only. PUSH = a run of 15m closes with RSI(14) > 70 in the 72 h before the signal, runs less than 1 h apart joined; its start low = lowest low in the 2 h before the run. LAST push = the one ending at the signal; PREV = the one before it. Pump start = last hour close within the low 20 % of the rise to the 4-day high.
| # | Sign of exhaustion (each = 1 point, expected BETTER) | Natural line |
|---|---|---|
| X1 | not the first push | ≥ 2 pushes in 72 h |
| X2 | divergence: higher price high than PREV with a lower RSI peak | yes |
| X3 | less volume: LAST's best hour < PREV's best hour (no PREV: < the pump's best earlier hour) | ratio < 1 |
| X4 | less result: LAST gained less % than PREV | ratio < 1 |
| X5 | nobody under water yet, room to fall: the +6 % target is still above the pump's VWAP | yes |
| X6 | the leg is broken: at least half of LAST's rise given back | ≥ 50 % |
| X7 | blow-off: at least half of LAST's rise came in the final hour before the high | ≥ 50 % |
| X8 | rejected at the top: upper wick ≥ half of the 15m candle that made the high | ≥ 50 % |
| X9 | buyers fading: taker-buy share in the hour before the signal below its 24 h average | < 0 |
| X10 | short covering, not new money: open interest (coins) down over LAST | < 0 |
| X11 | small traders chasing: accounts long / short ratio up over LAST | > 0 |
| X12 | target reachable without breaking support: the target is above LAST's start low | yes |
**Tests:** ① each sign yes vs no on B28 + live and per backtest period. ② MAIN: the SCORE = share of readable signs that say "exhausted" (≥ 8 readable): low third / middle / high third on fixed lines ≤ 1/3, 1/3–1/2, ≥ 1/2. Prediction: the higher the better. ③ every pair of signs (66, both "not exhausted"). Null: outcomes shuffled by day, max statistic over ① + ③. Filter bar as above. If the score does not rank trades, the theory's entry signs carry no information beyond today's filters and that is the finding.
