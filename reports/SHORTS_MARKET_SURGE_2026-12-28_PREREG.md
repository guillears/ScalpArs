# MARKET_SURGE for shorts: the crash guard turned around (plan, 2026-12-28, before any result)
Operator: "this is inverse with what we did with market crash maybe! that we cut longs, same might happen with EXH in those periods where DIST went bad".
Prior: DL 693 read a market REBOUND state (rebound shorts did better, EXH 42 · +3.10); DL 858 read new highs. New: the exact mirror of the crash rule, and a slow version.
- FAST (mirror of services/market_crash.py): BTC 1h close >= X % above its 24 h low AND above its 1h EMA50 AND daily EMA50 > EMA200 AND (24 h realised vol >= 2 x its 30-day median OR ETH >= X % above its 24 h low). X = 5 (mirror), 4, 3.
- FAST without the daily leg. SLOW: BTC 7 d >= 5 % AND above 1h EMA50 AND daily EMA50 > EMA200 AND within 5 % of the 90-day high.
- Sleeves: EXH, DIST, both; whole account 2025-26 and 2023-07 -> 2025-02 (EXH also 2020-09 -> 2023-06); B28 and live; random time shifts as control.
- Question 2: in DIST's worst stretches (worst separate 30-trade runs), how did EXH do?
- Pass: blocked shorts lose in both periods, P >= 0.95 by day blocks, >= 8 separate episodes, whole account better in both. Else no change.
