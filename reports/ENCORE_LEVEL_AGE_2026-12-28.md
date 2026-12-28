# ENCORE: how old is the price we need to reach? (2026-12-28) — NO CHANGE
Pre-registration: reports/ENCORE_LEVEL_AGE_2026-12-28_PREREG.md. Script: scripts/ENCORE_LEVEL_AGE_2026-12-28.py (argument = a scratch folder with the study's inputs, not kept). 151 re-buys, today's exit (DL 848), size 0.5 x 5x; 1 trade unscored (AIA, no daily data) and left in the "rest".
- SKYAI 12-26: breakeven level of the trail 0.1473, last traded 2026-06-29 = 180 days before.

| Level last traded | Trades | WR | Avg % | Giants >= +30 |
|---|---|---|---|---|
| < 7 days | 46 | 33 % | +11.80 | 8 |
| 7-30 days | 10 | 50 % | +34.45 | 2 |
| 30-90 days | 26 | 50 % | +13.16 | 6 |
| 90-180 days | 18 | 22 % | +1.53 | 1 |
| >= 180 days | 20 | 50 % | +6.22 | 3 |
| never | 30 | 40 % | +10.32 | 3 |

- Main read (>= 180 days) vs the rest: +6.22 vs +11.88, p 0.34; by era +7.31 vs +7.02 · -0.89 vs +6.70 · +10.08 vs +23.41. Skipping them: %/day +0.16 -> +0.11 · +0.49 -> +0.50 · +1.28 -> +1.21 (2021-24 / 2025 / 2026); loses 3 giants. FAILS (not worse in 3 / 3, average positive).
- Best neighbour (>= 90 days, never apart): 38 trades, 37 %, +4.00 vs +13.53, worse in 3 / 3 eras, p 0.11; %/day +0.16 -> +0.13 · +0.49 -> +0.55 · +1.28 -> +1.09; loses 4 giants. Fails too.
- Real trades: 1 with a level >= 180 days old before SKYAI (INIT 12-19, 456 days: a winner); SKYAI -10.2.
- Weaker, still profitable: information for the January size review, not a filter.

---
# Addendum 1: every pair on today's exit (102 variables, 653,667 zones, 150-151 trades) — no filter passes; one lead
- **BTC daily EMA50 over EMA200:** UP 87 · 43 % · +11.8, DOWN 64 · 34 % · +10.2; both positive in 3 / 3 eras. With the level age: >= 90 d & UP 27 · 41 % · +3.5, & DOWN 11 · 27 % · +5.2. 4h and 1h EMA50 / 200: no consistent side.
- **All pairs:** 742 zones lose in 3 / 3 eras, luck gives a median of 1,186. Best zone luck p 0.50 (wins), 0.21 (result clipped at +30); pairs with the level age p 0.47 / 0.76.
- **Lead: BTC at or under its 1h EMA20 AND market buys > 50 % of the coin's volume over 4 h.** Fitted cut (50.26 %, RSI version) 43 · 16 % · -3.5, negative in 3 / 3. Round cuts (0 / 50): 47 · 19 % · -1.56 (3 giants) vs 104 · 48 % · +16.87; eras -3.73 / +0.98 / -3.13; %/day +0.16 -> +0.19, +0.49 -> +0.48, +1.28 -> +1.37, all +0.43 -> +0.46; max DD -38 -> -20. **Corrected later the same day (exact minutes, AKE +146.5 is skipped): 48 · +1.52 vs 103 · +15.61, +0.43 -> +0.43.** B28 skips 1 of 5 (STRK -10.1). Live skips 0 of 1 (SKYAI: BTC 0.03 % ABOVE).
- Neighbours: buys > 49 +1.7, > 50 -1.6, > 51 -4.6 (27 trades, 0 giants), > 52 -1.8 (10) at the same BTC cut; a one-point shift moves the result → fragile. BTC under its EMA20 alone +8.2 with 7 giants.
- Same rule elsewhere: HT B28 14 · 64 % · +2.39 vs +2.21, HT backtest 2025 / 2026 +0.29 / +0.18 vs +0.12 / -0.37; WILLY -0.09 vs +0.02; master HT 6 · +0.75 vs 8 · +1.98, WILLY 7 · +0.50 vs 17 · +1.58 (tiny) → not confirmed.
- **Verdict:** below the frozen bar (luck p > 0.10, 3 giants lost, 2025 positive). **Then FAILED on independent trades the same day: reports/ENCORE_BTC_WEAK_CROWDED_2026-12-28.md.**
