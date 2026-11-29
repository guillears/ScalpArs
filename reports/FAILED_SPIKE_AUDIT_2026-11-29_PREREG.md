# FAILED_SPIKE audit (WILLY_HT) — pre-registration, 2026-11-29
Written before this study computed any winner / loser split, feature or alternative. **Already seen (so NOT blind):** the filter's blocked-vs-kept
averages on every block (DL 509 / 511 / 527 / 547 / 600 / 608 / 628 / 655), the depth buckets of DL 655 (losses concentrated at vs_vwap <= -1 in the backtest,
the live shallow −1..0 band 3 stops of 3), and the DL 662 theory tables. Only the splits INSIDE the refusals, the feature proxies and the alternatives are new.

## Rule under audit
`vs_vwap <= 0` blocks. vs_vwap = close of the last closed 5m bar (the red signal bar) vs a VWAP of typical price x base volume x typical price weights,
anchored at the SPIKE bar = the first 5m bar whose 30-min return >= 5 % (so the run-up BEFORE that bar is left out). 1-3 bars after the spike the average holds only those bars.

## Theory and predictions
T1 (causal, "holders underwater"): everybody who bought since the spike holds a loss and sells bounces. Predicts: deeper = worse (monotone, also inside the kept side: higher = better);
 stronger with LONGER anchors (more holders) and higher volume; the gap survives controlling red-bar size, bars since spike, dip, ATR.
T2 (proxy for the red bar): with a 1-3 bar anchor the rule only says "the red bar is big / closed low". Predicts: the gap vanishes inside strata of red-bar size and anchor age;
 red-bar size or close location separates equally; the effect sits in SHORT anchors.
T3 (proxy for a dead pump / time): predicts the gap vanishes inside strata of time since the spike or drawdown from the 6 h high.
T4 (market): predicts the gap changes sign with BTC daily trend / BTC 60-min return (window units).

## Tests
- Same walker on all blocks: entry = 1m open of the entry minute x 1.001, TP +6 net / SL −4 / 24 h, funding. Parity with booked fills and with the pricer first.
- Labels: WORKED (+1 % before the −4 stop), REACH (best move before the stop, capped at 24 h), NET (booked by the walker).
- Screen family: every feature in the coverage table, 1D median split + 2D median quadrants, inside (i) backtest refusals DESIGN+HOLDOUT, half-split by time (first half of the dates finds, second half tests), (ii) live refusals A, (iii) kept.
  Statistic = |Welch t|, min 10 per side. Null = labels shuffled within month (backtest) / fully (live) 1,000x, max over the WHOLE family. Market-wide features are averaged to one value per UTC day first.
- A separator is REAL only if its family-wise p < 0.05 on the discovery half AND same sign with p < 0.05 (single test) on the test half AND the same sign on A, B and C where N >= 10 a side.
- Alternatives (block budget = FAILED_SPIKE's own N where stated): cut sweep, depth bands, anchor variants, red-bar size, anchor age, depth / ATR, plus the bar's own controls. EXPLORATORY, month-shuffle p and family max.
- Ship bar = the locked expectancy bar; the two frozen gates are not touched. Fewer than 10 in a cell = noise.
