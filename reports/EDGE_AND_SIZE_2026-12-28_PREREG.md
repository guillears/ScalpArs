# How much edge does each live sleeve really have, and what size does it support? (2026-12-28, written before the results)
Operator: "act as a true quant please!" after two withdrawn October rules. Seen before: the plain averages per sleeve and DL 856's account figures. Prior: DL 547 / 716 / 784 (size by edge, three limits), DL 856 (whole account). New: uncertainty per sleeve by week, dependence on the best trades, joint size under a haircut, past-only sizing.
No new entry / exit rule is searched. Fixed choices:
1. Per sleeve, booked trades at today's rules, by period: average, 90 % interval from resampled WEEKS, P(average <= 0), average without the best 5 trades / best 5 %, cut in every trade that leaves zero.
2. Account 2025-02-03 -> 2026-11-13, daily contributions, resampled 14-day blocks, 4,000 paths of 365 days; averages cut 0 / 30 / 50 %; all sizes x 0.25 / 0.5 / 0.75 / 1 / 1.25 / 1.5: median and 5th percentile %/day, median and 95th percentile fall, P(fall > 50 %), P(year loses).
3. Each sleeve alone at x 0 / 0.5 / 1 / 1.5 with the others unchanged, 50 % cut.
4. Past-only sizing: each month multiplier = clip(half Kelly = 0.5 x mean / variance of that sleeve's past daily contributions, 0, 1), after 90 days of history; against fixed sizes over the same days.
5. B28 + live per sleeve beside the backtest average.
Decision: only a size that wins at the 50 % cut in growth AND fall is proposed. All trades are in-sample for the filters: the numbers are an upper estimate.
## Addendum 1 (operator: "change sizing doesnt make sense if the sleeve is profitable! … if the sleeve has 15% WR maybe it should be disabled") - before its results
Sizing is dropped as a proposal. New question: DIST on / off, always and after a bad stretch: win rate of the last 10 / 20 / 26 CLOSED trades <= 15 / 20 / 25 / 30 % -> the next 10 / 26 trades and the whole account with DIST paused until the shadow win rate recovers. Off is supported only if the trades after a bad stretch lose in both periods.
## Addendum 2 (operator: "DIST or EXH in bull period") - before its results
DIST off / EXH off / both off ONLY in a bull period. Four textbook definitions, none tuned: BTC daily EMA50 > EMA200; BTC above its 200-day average; both and BTC up over 30 days; within 10 % of the 90-day high with the daily trend up. Plus DL 859's rally for reference. Supported only if the sleeve's bull trades do not earn in both periods and the account improves.
## Addendum 3 (operator: "i mean bull rally maybe, new btc all time highs?") - before its results (DL 858 seen: DIST by new-high state; new here: EXH, run by run for both, on / off on the account)
States on closed hours: new BTC all-time high within the last 3 / 7 / 14 days; within 2 / 5 % of the all-time high; new high within 7 days AND BTC up >= 5 % in 7 days. DIST off / EXH off / both off only then. Supported only if the trades there lose in both periods (without 1-8 Oct too) and the account improves in both.
