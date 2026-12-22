# HT_TP_REJECT — sell after three failed tries just under the TP (PREREG, written 2026-12-21 before any number)

Operator (EDENUSDT HT 12-21, high +5.87 % at 07:26 UTC, TP missed by 0.19 %, stopped −3.65 % at 09:56):
"for sure there is something during the trade that should have marked the peak of 5.78% as a peak" → "yes pre-register and run it, theory first".

## Prior (not repeated)
- DL 676 near-TP lock (one touch within X % of the TP → stop to +F): HT fails on real fills and the backtest (X 0.25: 29 armed, 1 saved, 3 cut).
- HT_THEORY_EXIT 11-21 stall exits (no new high for N min after +2 / +3): almost never fire.
- STATE_EXIT 11-21 (BTC 5 / 15 / 60 min, funding, OI, taker L/S as in-trade exits): 0 survivors.
- DL 716 Route B order-flow exits, DL 768 one-minute shock, DL 772 crowded pause: all FAIL.
- **New here:** COUNTING separate rejections in the band just under the TP. No prior test counted repeated failures at the same level.

## Theory
An HT winner normally prints its TP in one push: buyers are still chasing the spike. When price comes back to just under our TP several times
over a long stretch and is turned back each time, a seller is defending that level, and the buyers that were chasing are gone. The trade is no longer
a spike continuation; it is a range top, and from a range top the path back to −4 % is longer but more likely than the last 0.5 %.
Cost: trades that are turned back two or three times and then break through (those keep +6 today).

## Rule (primary, frozen)
- Walk the 1m bars from the entry bar with today's exit (TP +6 %, stop −4 %, 24 h; same bar TP + stop = stop) — the HT_DELAY walker.
- **Band:** a bar whose high is ≥ entry × 1.055 and below the TP price (within 0.5 % of the TP, not filled).
- **Try:** a maximal run of consecutive band bars. A try ends at the first later bar whose high is below the band.
- **Fire:** when the 3rd try ends AND the 3rd try started ≥ 20 min after the 1st try started → sell at the close of the bar that ended it
  (taker 0.05 % + 0.10 % slip, as the walker's stop). The stop / TP checks of that bar come first.
- Funding is not modelled (same as the walker; the fired exits are earlier, so they hold fewer settlements).

## Cohorts
- Real: the DL 798 / HT_DELAY cohort (master 13 + batch 31 = 44, today's stack), entry = booked price. **EDEN is the motivating case: shown on its own line, kept OUT of every leg.**
- Backtest: the HT_DELAY backtest set (HT_BEAR2D bt_fills, crash-kept; 2025 120 · 2026 216), entry = open of the entry minute.
- Same 1m cache as HT_DELAY (reports/HT_DELAY_2026-12-21_data/k1m).

## Pass bar (all must hold → CANDIDATE, operator decides; else NO CHANGE)
1. ≥ 5 fires in the backtest (else untestable → NO CHANGE).
2. Paired Δ (rule − today, %/fill over all fills of the set) > 0 in BT 2025, in BT 2026, and on the real fills (master + batch).
3. Backtest pooled Δ > 0 without its best 3 fills; real Δ > 0 without its best 1.
4. Backtest day-block bootstrap 95 % lower bound of Δ > 0.
5. DCR / max DD / worst day (one size 0.75 × 0.24375 × 8) shown before → after per set; shown, not a leg.

## Sensitivity (shown, never decides, never re-fit): band 0.3 / 0.5 / 0.75 % × tries 2 / 3 / 4 × span 0 / 20 min.
Fires are split into **saved** (today STOP / TIME-loss → rule better) and **cut** (today TP → rule worse).
