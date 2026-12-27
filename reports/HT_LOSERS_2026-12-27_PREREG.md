# HT losers vs winners with the live batch (pre-registered 2026-12-27, before any split was computed)
Trigger: SKYAIUSDT HT live 12-27 (-4.05 %, peak +3.0). Real = master kept (B25-B27) + B28 kept + live, today's filters and exit (+6 / -4 / 24 h). Backtest = the 336 fills of HT_PREMIUM 12-21.
Known before: BTC 1h ADX > 27 looked worse on HT AS BOOKED (seen in the DIST study) -> T4 is not blind on real; the backtest decides it.
Theory (HT buys a dip of a coin still in play): T1 number of HT entries on the coin in the 3 days before (>= 2 bad) · T2 previous HT on the coin within 3 days was a loss (bad) · T3 far under the coin's 7-day high (deeper tercile bad) and last 24 h high older than 12 h (bad) · T4 BTC trending down: 1h ADX > 27 and -DI > +DI (bad).
Then exhaustive 1D (median, terciles) and every-pair 2D (median quadrants) on every stamp >= 80 % covered + the rebuilt BTC / ETH / coin features; day-clustered sign-flip null for max |t|.
Pass = same sign on real AND in both backtest years, family p < 0.10 on the backtest, removed group average < 0. Otherwise no change.

## Addendum - independent check on REFUSED HT signals (frozen 2026-12-27 before any outcome was read)
Rule, frozen: BTC 1h ADX(14, last closed hour) <= 20 AND coin high-low range over its last 24 closed 1h candles <= 40 %. Exit +6 / -4 / 24 h net, HT's.
Cohort: HT signals refused by another HT filter or never filled, NOT among the 336 backtest fills or the 51 real fills (same coin within 60 min = the same signal, dropped); one trade per coin per 24 h holding window.
PASS = zone average < 0 AND below the rest, one-sided p < 0.10 on the difference (day-block bootstrap), zone below the rest in both 2025 and 2026, zone N >= 30. PASS -> recommend the filter (operator decides). Otherwise dropped, no re-fit of the cuts.
