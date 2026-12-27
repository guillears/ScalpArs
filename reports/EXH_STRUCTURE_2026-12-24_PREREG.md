# EXH × the coin's own price structure — pre-registered 2026-12-24, before computing

Operator: "We need to fix EXH shorts, what do we have in watchlist, make a deep dive in current batch + B28 … focus on theory of whats the trade about".
**Prior (not repeated):** exits DL 603 / 609 / 728 / 732 / 753 / 790 / 791 / 793 + stop 8 % and stop at the top (12-24) · BTC / market state DL 643 / 650 / 694 / 759 / 760 / 763 / 769 · every live stamp 1D + 2D on 49–52 real fills (DL 734 / 735, p 0.69) · 26 backtest variables 2D (DL 694, p 0.67) · funding / OI squeeze DL 674 / 758 · order book and tape DL 771 · late signal ≤ −25 % under the top DL 757 · run-up + stale high DL 747.
**New:** where the pump sits in the coin's own history, and its shape at the entry. None of these is stamped live or was scored before.

**Theory.** EXH bets that a spike has run out of buyers. That is likely when the pump hits people waiting to sell (it is still far under old highs), when it was big enough to leave trapped late buyers, and when the turn has already started. It is unlikely when the coin makes new highs (nobody above is waiting to sell, every short is under water and must buy back), when it was already in a strong rise, or while price is still pressing on the top.

| cell | zone (expected WORSE unless said) | definition at the entry, closed candles only |
|---|---|---|
| N1 | new high | top of the last 24 h > highest high of the 30 days before those 24 h |
| N2 | far under old highs (expected BETTER) | top ≥ 30 % under the 90-day high |
| N3 | not turned | given back < 20 % of the rise (top − 24 h low before the top) |
| N4 | late | given back > 60 % |
| N5 | already a runner | coin up ≥ 30 % over the 7 days before the last 24 h |
| N6 | small pump | rise from the 24 h low to the top < 20 % |
| N7 | pressing on the top | highest high of the last hour within 1 % of the top |

**Data:** backtest 1,649 fills on today's stack (TP 6, own stop, 24 h, funding in) DECIDES robustness; B28 63 kept fills and the live fills are shown first. Daily candles closed ≥ 24 h before the entry for N1 / N2 / N5; 15m candles for the shape.
**Pass (filter candidate):** zone avg < 0 or blocking it raises %/day; zone < rest with day-clustered family p ≤ 0.05 over the 7 cells; ≥ 5 of 6 half-years the same way; max DD not deeper; B28 not against. N2 passes as "trade only there" under the same bar.
**Then exhaustive:** all new continuous variables + the 24 known-at-entry backtest variables, 1D terciles and every 2D median quadrant with at least one new variable; day-cluster sign-flip null of the largest |t|; anything under it is luck. 7 + the exhaustive family are counted. No threshold is moved after the read.
