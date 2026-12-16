# HT — sell on a one-minute shock after the trade has been well up (PRE-REGISTRATION, 2026-12-16)

Written and frozen BEFORE any outcome is computed. Research only; no bot / config change.

**Question (operator, OUSDT HT long 12-16: entry 11:00 UTC 1.0064, peak +4.8 % at 13:48, a −3.5 % one-minute candle at 13:50, stop −4.37 %
at 13:55, then a bounce to 0.985 within a minute):** "is hard to believe there was no variable that indicates EXIT NOW before dropping all the way
down to SL" → "yes pre-register and run it, theory first".

**Prior studies (not repeated):** DL 600 exit grid (40 TP × stop × hold cells, none positive in both eras) · STATE_EXIT 11-21 (in-trade state
signals on 5m / 15m: nothing) · DL 676 near-TP profit lock (no sleeve passes) · DL 716 Route B order-flow / liquidation exits (cut winners:
every kept HT fill that reached +3 % went on to TP 6). **New here:** the trigger lives on the ONE-MINUTE timescale and only after the trade has
already been well up — a sudden one-minute collapse from near the TP, which 5m / 15m reads cannot see (OUSDT's peak and crash share one 15m bar).

## Theory
HT buys a pumped coin's dip and sells at +6 net. Near the TP the trade sits on top of a fresh burst of buying. When that burst ends and a
large seller (or a cascade of long stops) hits, the price can fall several % in one minute; with no buyers left below, the fall continues to
the stop. A healthy pullback on the way to the TP is gradual; a one-minute collapse of ≥ 3 % right after the trade was ≥ +4 % up is the
signature of the buyers being gone. Prediction: selling at the close of that minute saves more on the trades that go on to the stop than
it gives up on the trades that recover to the TP.

## Rule (frozen)
- Armed once the 1m HIGH has reached ≥ +A % above the entry price (price %, gross) — primary **A = 4**.
- Fires on the first later 1m bar (inside the 24 h hold, before TP / stop) whose close ÷ open − 1 ≤ −S % — primary **S = 3**.
- Exit = that bar's close, market (taker fee, 0.10 % slippage as the stop), funding to that bar.
- Bar order: a bar touching the stop → stop first (as today's walker); a bar touching the TP → TP first; else the shock check at the close.
- Family (shown, luck-tested): A ∈ {3, 4, 5} × S ∈ {2, 3, 4} = 9 cells; the primary is decided alone, the other 8 inform only.

## Data
- **Backtest:** the 363 G-generator HT fills 2025-02 → 2026-12-14 (reports/HT_REGIME_2026-12-14_data/ht_signals_g363.csv; today's filters,
  DL 755), walked on the local 1m cache with the DL 755 walker (scripts/STATE_EXIT_2026-11-21_common.walk; E = 1m open × 1.001; TP +6 net
  maker / stop −4 / 24 h, taker + maker fees, real funding). **Parity first:** the plain walk must reproduce g363.net (else stop and report).
- DESIGN = 2025, HOLDOUT = 2026.
- **Real:** the 35 kept HT fills (reports/HT_REGIME_2026-12-14_data/real_fills_regime.csv) re-priced from the booked entry + every HT fill
  closed 12-14 → 12-16 (incl. OUSDT) — in-sample (OUSDT motivated the rule), shown, never deciding.

## Reads
1. Per cell: fires · of which today's outcome was STOP (saved), TP (cut), TIME · Δ = rule − today per fill (0 where it does not fire) · mean Δ on
   all fills, DESIGN / HOLDOUT, per half-year.
2. Exit-counterfactual discipline (CLAUDE.md): split saved vs cut; fills where the rule does not fire must show Δ = 0.
3. Day-block bootstrap 95 % CI of mean Δ (2,000, fixed seed); family-wise max-t over the 9 cells (recentred day-block bootstrap) → the
   primary passes the luck test only if its t exceeds the 95th percentile of the max.
4. Leave-one-day-out: mean Δ without the best day.
5. Before → after at one size (HT X = 0.75 × 0.24375 × 8 = 1.4625): %/day (DCR over every calendar day, close day), max DD, worst day.

## Pass (all, primary cell)
mean Δ > 0 with day-block 95 % CI lower bound > 0 · Δ > 0 in BOTH DESIGN and HOLDOUT · luck test passed · Δ stays > 0 without the best day ·
DCR up without a worse max DD. Pass → an observe line on live HT fills (frozen rule, shadow-priced), arming only by the operator.
Fail any → FAIL, no line. Never re-fit A / S on the data that failed.
