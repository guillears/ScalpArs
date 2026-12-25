# DIST / EXH shorts: close just before a large funding charge and reopen after it — pre-registration (2026-12-24, written before any result)

**Trigger:** BABYUSDT DIST short 12-24, charged 0.945 % ($21.56) at 16:00 UTC, 75 min after the entry. One trade = the idea only. Operator: "yes, test the close and reopen idea, theory first".
**Prior studies:** DL 616 (skip, half size, funding budget, time stop, net TP / SL: all refuted; the paying shorts are the better ones) · DL 566 (no entry within 15 min before an adverse settlement) · DL 758 (EXH at extreme negative funding: refuted) · DL 789 (ENCORE longs before a settlement: not testable). **New here:** leaving for a few minutes and coming back with the same levels.

## Theory
1. **Ex-dividend (against the idea).** Funding is a known payment at a known minute, like a dividend. Longs collect it, so before the charge the price should carry it and right after it should fall by about the same amount. A short that holds pays the charge but earns the fall; a short that steps out saves the charge and misses the fall. Expected gain ≈ 0, minus two extra market orders.
2. **Crowded doors (against).** Other shorts do the same thing: they buy back before the stamp (pushing the price up as we buy) and sell after it (pushing it down as we sell). We would be trading on the wrong side of both.
3. **Unearned cost (for).** If the coin's buyers do not react to funding, there is no fall; then stepping out saves the whole charge minus the costs. This is the only way the idea pays.
**What decides:** the average fall of the price across the stamp as a share of the charge. Share ≈ 1 → theory 1; share ≈ 0 → theory 3.

## Rule tested
At a settlement the short pays |rate| ≥ X: buy back at the open of the last minute before the stamp, sell the same quantity again Y minutes after it. Target, stop and 24 h limit stay where they were. If the original exit falls inside the gap, the trade is not reopened. The last-minute estimate of the rate is taken as equal to the settled rate (small look-ahead, in favour of the idea).
Gain per event, % of notional = charge saved − (price fall missed) − cost. **Cost of the two extra orders: 0.30 %** (2 × 0.045 fee + 2 × 0.10 slippage); sensitivity 0.15 and 0.50.
**9 cells:** X = 0.25 / 0.50 / 1.00 % × Y = 1 / 5 / 15 min. **Primary: 0.50 %, 1 min.**

## Cohorts
- Backtest: today's EXH and DIST signals, exits (EXH TP 6; DIST TP 10 or 5 % above the 24 h low, 2 % room) and filters, 1m candles, real funding history, one position per coin.
- Real: closed EXH + DIST fills (paper and live) from their booked entry to their booked exit.

## Pass (all)
① mean gain per event > 0 with a one-sided 95 % day-block bootstrap, corrected for 9 cells by a max-statistic · ② > 0 before 2026 and in 2026 · ③ > 0 on EXH and on DIST · ④ > 0 at cost 0.50 % · ⑤ not negative on real fills · ⑥ %/day of the sleeve up, max DD and worst day not worse. Fewer than 30 events or 15 days in a cell = not testable.
Pass → brought to the operator, after a check on ticks. Fail → no change; the question is closed.
