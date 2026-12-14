# Addendum 1 to THEORY6 — ⑦ FLATBASE thesis-invalidation exit + ⑧ PATH ANATOMY (DIST · EXH · FLATBASE) — PRE-REGISTRATION (written 2026-12-14, BEFORE any outcome of these tests was computed)

Operator 2026-12-14: "what about flatbase? makes sense a similar analysis?" · "for sure this analysis might find something! else, re check with other
variables! why, because the duration of the trades are TOO long! DIST, EXH, and flatbase … jumping between profitable and non profitable most of
the times … at the end it seems more 'luck' rather than a technical analysis bot". Research only. Common rules = §1 of
reports/THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md (cohorts, futures only, totals + one-size DCR, day-block bootstrap seed 14, exit pass bar, live-stopped
saved-vs-cut split, fresh evidence = fills after this file's commit). Report order (operator): CURRENT BATCH first, then master, then backtest.

## Prior-study check
DL 750 (112 Flatbase exit cells — all price distances, fixed / ATR) · DL 618 (in-trade 5m state exits on FB / HT / EXH: null) · DL 622 (max-hold caps:
keep) · DL 752 (DIST 4 h / 12 h time stops: lose on the backtest). New: ⑦ a STRUCTURAL Flatbase exit (the spike VWAP reclaimed) · ⑧ a direct measure of
path noise and of WHEN the outcome is decided (never measured; it decides whether any earlier exit can work).

## ⑦ FLATBASE — thesis-invalidation exit
Theory: Flatbase shorts a pump that failed back below its spike-anchored VWAP (trapped buyers above it). A close back ABOVE that VWAP = the buyers
are not trapped → exit at that close (market, taker + 0.10 model slip) instead of the +10 % price stop; net TP +5 and 72 h unchanged.
VWAP = the engine's convention (services/flatbase.py: typical price weighted by volume × typical price, anchored at the spike bar, 5m bars, running
forward). Variants (3): **V-1H** the first CLOSED 1h bar (UTC hour) whose close > the running VWAP · **V-4H** the first closed UTC 4h bar whose close >
the running VWAP · **V-1H-AFTER4H** V-1H, but only for bars closing ≥ 4 h after the fill. Benchmark: today's Flatbase exit (net TP +5 / price stop +10
/ 72 h, real funding where the source has it). Cohorts: B30 batch real fills on today's stack (21 incl. the 3 HH re-admits when their paths exist) ·
master (the DL 723 pin, 20) · backtest 610 (reports/FLATBASE_REDESIGN_2026-12-12_data, paths.pkl). Pass bar = THEORY6 §1 exit bar (backtest
decides; half-years ≥ 4 / 6; real fills Δ ≥ 0).

## ⑧ PATH ANATOMY — is the outcome decided late (luck) or early (exitable)?
Descriptive first, then one pre-registered test. Per fill, on the futures 1m path from the fill to its booked / today's-exit close, P&L % of
notional net of entry cost (short sign for DIST / EXH / FB):
1. **zero-crossings** = number of sign changes of the 1m close P&L (hysteresis ±0.2 % to ignore tick noise) — winners vs losers, per sleeve.
2. **time in profit** = share of minutes with P&L > 0; **time to settle** = minutes until the P&L never crosses back through 0 again.
3. **MFE / MAE** = best / worst P&L before the exit, and which came first.
4. **duration** winners vs losers; share of winners that were ≤ −2 % at some point (survived a drawdown) and of losers that were ≥ +2 % (gave back).
5. **WHEN IS IT DECIDED (the test):** at checkpoints k ∈ {15 min, 1 h, 4 h, 12 h} (fills still open at k), the AUC of P&L(k) for predicting the final
   win / loss, per sleeve, with a day-block bootstrap CI (4,000, seed 14). Pre-registered reading: AUC(1 h) ≥ 0.70 with the CI lower bound > 0.60 =
   "decided EARLY" → an early cut / lock rule is worth designing next (a NEW pre-registration); AUC stays < 0.65 until 4 h = "decided LATE" → exits
   cannot be the lever; the next studies are entry quality and trade design (holding period, TP / stop geometry). In between = "mixed", reported
   as such. Cohorts: B30 batch real fills (DIST 25, EXH 66, FB 19 as traded, and the today's-stack kept subsets) first, then master (FB), then the
   backtests (DIST 1,493 / EXH 1,672 / FB 610) — the backtest decides the reading.
No rule is shipped from ⑧; it only routes the next study.
6. **MARKET SHIFT DURING THE HOLD** (operator, same message thread: "we detect a good signal, but then we might be staying too long in the trade,
   in the middle market might shift easily, we do not have that control"): per fill, BTC's return from the fill to the exit (futures 1m), the
   share of top-150 coins up at entry vs at exit (1h klines), and BTC's max adverse move during the hold (for shorts: max BTC rise). Winners vs
   losers per sleeve; share of losers whose BTC adverse move ≥ +1 % / ≥ +2 % vs winners'. Descriptive (post-entry); it feeds ⑨.

## ⑨ MARKET-SHIFT EXIT (DIST · EXH · FLATBASE) — the in-trade control the operator asks for
Theory: the signal is coin-specific, but a market-wide bounce mid-trade squeezes every short at once (B30: EXH / FB losing days = BTC up, more coins
up). Rule: exit a short at the close of the first CLOSED 1h bar (UTC) at which BTC's futures close is ≥ **+1.0 %** above BTC's price at the fill
(market, taker + 0.10 slip); sensitivity **+2.0 %** (reported, not decisive). Each sleeve's own exit otherwise. Same cohorts, order and exit pass bar
(THEORY6 §1) per sleeve; the live-stopped saved-vs-cut split; fills the rule never touches show Δ = 0. A pass is per sleeve.
Prior check: DL 618 (5m in-trade STATE exits incl. market states — null on FB / HT / EXH) is the closest; new here = a BTC-move trigger anchored at the
fill price, on DIST too, read with ⑧'s timing.
