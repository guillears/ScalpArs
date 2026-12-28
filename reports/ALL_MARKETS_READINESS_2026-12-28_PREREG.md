# Is the bot ready for every market condition? (2026-12-28, before the results)
Operator: "we are building for all market conditions! If i want to leave the bot running on its own it must be ready!"
1. Seven conditions that do not overlap, round numbers, BTC only, closed hours, first match wins: CRASH 24 h <= -5 % · RALLY (DL 859) · BULL PULLBACK trend up and 7 d <= -5 % · BULL QUIET trend up, rest · BEAR BOUNCE trend down and 7 d >= +5 % · BEAR FALL trend down and 7 d <= -5 % · BEAR QUIET. Trend = daily EMA50 vs EMA200.
2. Every sleeve x condition: trades, wins, average, both periods, weeks-resampled P(average <= 0); account per condition. A GAP = average <= 0, or < +0.3 with P > 0.25, on >= 20 trades.
3. Protections for the rally, compared on the account in both periods, with 1-8 Oct in AND taken out of the history (a protection must not cost much when October never happens): DIST off in a rally / at new highs (3 days) / either; DIST skip when coin >= 30 % in a rally; EXH A30 filter (DL 860) ; EXH off in a rally; combinations. No size cuts.
4. Choice: least cost without October and smaller fall in both periods; no new cut is searched.
