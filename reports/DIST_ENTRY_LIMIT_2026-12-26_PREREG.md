# DIST_ENTRY_LIMIT — pre-registration (2026-12-26, frozen before any result; research only)
**Question (operator, on the DIST entry cost of 0.92 % per live trade): "How we solve this ?"**
**Already answered (DL 599, reports/DIST_ENTRY_TIMING_2026-11-20.md):** deciding 1–2 min before the close loses (HOLDOUT −230 / −331); delay costs
−0.32 %/trade per minute; the backtest enters at the first trade after the close, so it does not contain the delay. FLATBASE and EXH limits ABOVE the
signal price were worse. **New here:** a DIST limit AT or just under the signal price, and a skip when the price already ran.
**Theory.** For: the fast drop after the close is partly our lateness and thin books; a pumped coin often bounces inside minutes, so a patient sell
gets the signal price back. Against: the trades that never bounce are the ones that work best (adverse selection) — a limit keeps the losers and
misses the winners. The number that decides is the result of ALL signals, missed ones counted as 0.
**Cells (12 + 2):** sell limit at the signal close × (1 − x), x ∈ {0, 0.3 %}; waits {5, 15, 60} min; unfilled → {no trade, sell at market then}.
SKIP when the fill would be > 0.5 % / > 1.0 % under the signal close (real fills only: the backtest has no seconds).
**Model.** 1m bars. No fill in the first minute unless its close is back at the limit; later bars fill when the high goes ≥ 0.02 % through; fill at the
limit, maker fee. Exit B from the real fill price (TP min(20×ATR, 10) · stop min(1.5×ATR, 6) · 24 h), stop checked in the fill bar too. No funding.
**Baselines.** Real: the bot's own fill price and time, same walk. Backtest: entry at T (what it assumes) and at T + 1 min (too late): today's bot sits between.
**Pass:** real fills Σ per signal better than today AND without the best trade; backtest per signal better than the T entry − 0.3 pts in both periods
(before / from 2025-07) and in ≥ 5 of 7 half-years. 14 cells → a single narrow winner is not a pass.
