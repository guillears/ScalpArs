# HT_DELAY (2026-12-21) — pre-registration, written before any number

**Question (operator, after SKYAI 12-20 −4.00 %: "a couple of minutes later of entry and we wouldn't have exit at SL but yes at TP"):**
does entering FRENZY_WILLY_HT 2 or 5 minutes later than today, on today's exit, earn more?

**Prior study (do not repeat):** reports/HT_WILLY_2026-11-20.md: random minutes after the signal ≈ the real entry (+0.09 ± 0.6 %/fill),
dip-depth delay rules R1 / R3 FAIL. NEW here: a plain fixed-time delay (+2 / +5 min), priced on the REAL fills as well as the backtest.

**Cohorts (today's stack + exit):**
- real = the DL 798 cohort (scripts/HT_LOSERS_CROWD2D_2026-12-20.cohort): 44 fills — master 13 · current batch 31.
- backtest = reports/HT_BEAR2D_2026-12-10_data/bt_fills.csv, MARKET_CRASH-kept (crash != 1), split 2025 / 2026.

**Pricing (identical for every variant, 1m Binance futures klines):**
- D0 = today: real → the booked entry price at the fill time; backtest → open of the 1m bar at te.
- D2 / D5 = open of the 1m bar starting 2 / 5 minutes after the fill minute (real: floor-to-minute of opened_at; backtest: te).
  The signal never dies in the wait: the delayed entry is always taken.
- Exit (today's HT): TP +6 % · stop −4 % · 24 h time exit at the close; walked from the entry bar inclusive; a bar touching both = stop.
- Costs on every variant: entry taker 0.05 % · TP maker 0.02 % · stop / time taker 0.05 % · stop slip 0.10 %. No funding (same on all).
- Parity printed: D0 walk vs booked net on the real fills (outcome agreement + mean gap).

**🔒 Verdict bar (frozen):** a delay becomes a candidate (operator decides, through the expectancy gates) only if ALL hold:
① Δ %/fill > 0 on master · ② on the current batch · ③ on backtest 2025 · ④ on backtest 2026 ·
⑤ backtest day-block bootstrap (2,000) one-sided 95 % lower bound of Δ > 0 · ⑥ Δ > 0 without the best 3 backtest fills and without the best 1 real fill.
Else NO CHANGE. Two delays are tried → stated as 2 tries (no other delay will be tried on this data).

**Shown per set:** N · WR · avg % · Σ for D0 / D2 / D5 · Δ · saved (D0 stop → Dk TP) / lost (D0 TP → Dk stop) counts ·
daily compound at one size X = 0.75 × 0.24375 × 8 = 1.4625 before → after (every calendar day of the set) · max DD · worst day.
