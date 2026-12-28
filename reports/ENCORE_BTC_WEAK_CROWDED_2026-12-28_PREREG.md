# ENCORE: skip when BTC is weak and the coin is already crowded with buyers — deep dive (pre-registration, 2026-12-28, before any result)
Rule R (cuts frozen from the round version): BTC's last closed 1h candle at or under its EMA20 AND market buys > 50 % of the coin's volume over the last 4 closed hours.
**Theory.** ENCORE buys a coin 10 % above a first pump; it only pays when NEW money keeps coming. (a) BTC under its hourly average = money leaving risk, fewer new buyers. (b) Buyers already lifting offers for 4 h = the eager buyers are in, and are the next sellers; a price that rises while market SELLS dominate is being absorbed (patient demand, short covering) and can go on. Either alone can be fine; together nobody is left to buy.
**Reads**
- P1 dose: inside buys > 50 the weaker BTC the worse; inside weak BTC the more buys the worse.
- P2 independent trades (the deciding read): the other simulated re-buys of the same study family (710 rows) that are NOT the 151 and not the same coin within 5 days of one of them, same exit (DL 848). R group must average <= 0 AND be below its rest with permutation p <= 0.10 (era-blocked, result clipped at +30).
- P3 mechanism: R trades should die early (small best gain) and BTC should go on being weak after the entry.
- P4 definitions: BTC EMA13 / 25 / 30 / 50 and buys over 2 / 3 / 6 / 8 h: at least 6 of 8 neighbours keep the R group below the rest by >= 5 points and its average <= +1.
- P5 luck of dropping: random skips of the same number of trades per era — how often are both the daily return and the max drawdown as good?
- P6 instead of a skip: wait up to 24 h for BTC's 1h close above its EMA20, then buy if the coin is not under the first signal price by more than 4 %.
**Decision:** arm-worthy only if P2 passes, P4 passes and the daily return does not fall in the backtest and B28. Otherwise watchlist with the cuts frozen. The master / B28 / live real trades are shown apart.
