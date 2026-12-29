# Short ENCORE after a LOSING EXH (pre-registered 2026-12-29)
Study record. Written before any outcome was computed. Trigger case: BANANA 12-29 (EXH stopped at −6 %, then back under the entry) — the motive, never evidence. Operator: "evaluate if encore short can enter even after a lost, not necessary after a win".

## Prior work
DL 649 / 760 / 868-era checks: a normal EXH signal on the same coin after a losing one is neither better nor worse. DL 870: re-short after a WIN (flat base, BTC not rising, a 5m close 10 % under the entry) 132 · +2.56. NEW here: that same collapse rule started from a stopped EXH.

## Theory
For: the flat base and the collapse do not care whether our first short won; a stop only says we were early. Against: after a win the coin has already failed once; after a stop buyers have just shown strength, and the 10 % fall from the entry is about 16 % from the stop, so more of the drop is gone.

## Setup
Kept EXH trades (today's rules) that closed at a loss at their stop; those closed by the 24 h limit shown apart. Same conditions as DL 870 at the trigger: flat base by either measure, BTC ≤ 0 % over 4 h, 24 h volume ≥ $20M. Same exit: +10 / −10 net, 5 days. Same size. One position per coin; a setup is dropped while a Short ENCORE after a win holds the coin.

## Triggers
- MAIN: a 5m close ≥ 10 % under EXH's entry within 24 h of the stop (today's rule unchanged).
- Family A, under the entry: 0 / 2 / 4 / 6 / 8 / 10 / 12 %, window 24 / 48 / 72 h.
- Family B, under the highest price since the stop: 6 / 10 / 15 / 20 / 25 %, window 24 / 48 / 72 h.
## Pass (MAIN, or a family member whose neighbours agree)
≥ 30 trades, ≥ 20 days, average > 0 with day-bootstrap P ≥ 0.95, positive in 2023-24 AND 2025-26, positive without its best 3, whole account (today's bot INCLUDING Short ENCORE after a win) better in both periods with drawdown not deeper by > 3 points, B28 / live not contradicting; a family pick must also beat the luck of the 36 cells (p ≤ 0.10). Then 1m confirmation before any proposal.

## Addendum 1 — operator: "entering encore short if after x time is below the entry price of first EXH trade" (frozen before computing; the results above were known: the "10 % under" trigger failed)
Theory: the stop said "too early". If the price is back under our first entry and stays there, the new high was rejected and the late buyers are trapped above. Time under the entry replaces the size of the fall.
- C (checkpoint): X hours after the stop, the last 5m close is under the EXH entry → short at the next open. X = 1 / 2 / 4 / 6 / 12 / 24.
- H (held): the first time the 5m closes have stayed under the EXH entry for X hours in a row, within 48 h of the stop. X = 0.5 / 1 / 2 / 4 / 6 / 12.
- Exits: E1 = Short ENCORE's (+10 / −10, 5 days, main) · E2 = EXH's (+6 / −6, 24 h).
- Conditions: none · BTC ≤ 0 % over 4 h · flat base · both. Volume ≥ $20M always.
- Cohort: EXH kept by today's filters that hit their stop, backtest, B28 and live. Pass bars as above; the winner must have agreeing neighbours in X and beat the luck of the whole family.
