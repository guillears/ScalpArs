# ENCORE — squeeze vs breakout burst exit — PRE-REGISTRATION

Frozen 2026-12-18, before any open-interest number of the backtest re-buys was computed. Follow-up of reports/ENCORE_EXIT_SEARCH_2026-12-18.md (all 17 cells fail; the spike limits help most fires, median +7…+10, but cut the giants BR / FHE / POWER / AKE).

## Operator ask
"this is not a spike manipulated with usual dump after?" → "yes pre-register and run it, theory first".

## What INIT showed (motivating, not evidence)
02:26:08.74 → 08.87 UTC market buys swept +10.6 → +24.9 % (≈ $2.9M bought vs $0.8M sold in 10 s); open interest 94.96M → 90.96M coins (−4.2 %) between the 02:25 and 02:30 snapshots while price rose; ≈ 68 % of accounts short (L/S 0.47); funding normal. Price < pre-spike level 3 min later. = short squeeze / stop cascade, then the fade.

## Theory (written before numbers)
- **Price up + OI DOWN = positions closing.** In a burst that means shorts being forced out (stops, liquidations). That buying is one-off: once the shorts are gone nobody is left to buy → the burst fades (INIT). Sell into it.
- **Price up + OI UP = positions opening.** New longs (and shorts selling into them) → fresh money arriving; a real breakout leg, the kind a giant is made of (BR, FHE). Keep riding.
- Prediction: on the giants' violent minutes OI RISES; on the round-trip bursts OI FALLS. If true, a squeeze-only sale keeps most of the spike-limit help (median +7…+10 per fire) and spares the giants. If the giants' bursts are squeezes too, the idea dies (a giant can start with a squeeze and continue).
- Risk: 5m OI is coarse; the fade can be faster than the snapshot (INIT: back to +6 by 02:29, the 02:30 snapshot is the first after the burst). The live engine could read OI in real time (/fapi/v1/openInterest); the backtest cannot → the backtest version is SLOWER than a live build (conservative for the candidate).

## Rule (frozen)
On top of today's exit (−10 net stop · 5 × ATR(1h) trail · buyers-fade @30 · 120 h):
1. **Burst** = a finished 1m bar whose high ≥ the previous 1m close + m × ATR(1h) and ≥ entry × 1.10 (m = 2 or 3; the SPA2 / SPA3 trigger, here only DETECTED after the bar, no resting order).
2. **OI check** = open interest (coins, Binance 5m metrics) at the first snapshot whose time ≥ the burst bar's end, vs the last snapshot ≤ the burst bar's open. Snapshot usable from its time + 1 min.
3. **SQUEEZE** (OI change ≤ cut) → market sale at the open of the first 1m bar ≥ snapshot time + 1 min. Cuts: **< 0** and **≤ −2 %**. Non-squeeze bursts → nothing; later bursts are checked again.
4. Missing OI data → no signal (today's exit).
Cells: SQ2_0 · SQ2_2 · SQ3_0 · SQ3_2. **Control (theory check, not a candidate):** BO2_0 = same sale when OI ROSE (> 0) at m = 2 — theory says it must be WORSE than SQ2_0; if it is not, OI does not separate and any SQ result is luck.

## Pass rule (frozen — same as DL 776 / ENCORE_EXIT_SEARCH)
Paired Δ vs today on today's one-per-coin set (winsorised ± 100): > 0 in 2025, 2026 AND 2021–24 · > 0 without the best 3 in 2025–26 AND 2021–24 · 2021–24 day-bootstrap studentised max-null p ≤ 0.10 over the 4 SQ cells · AND the theory check: SQ2_0 Δ > BO2_0 Δ in both eras. Shown, never deciding: giants cut, fires, OI change on the SPA2 fires split giants (today ≥ +100) vs the rest, own-set risk view, the 5 REAL ENCORE fills (OI from the Binance API 5m history).
A pass = CANDIDATE for the operator (live build would read OI in real time; one change at a time; tight revert). Fails only on p → observe line. Else no change.
