# ENCORE — in-session descriptive reads (2026-12-18): per half-year · BTC daily regime · regime × variable 2D · exits by ATR at entry

**Status:** descriptive, POST-HOC reads made in the session to answer operator questions; NOT pre-registered, never decide. The scratch scripts were not kept (they reused `scripts/ENCORE_EXIT_SEARCH_2026-12-18.py` build() / one() / path() on today's set: R ≥ 1, CHURN skip, one position per coin; crash guard NOT applied → 2025-26 109 · 2021-24 49; averages cap each trade at +100 where noted). The pre-registered follow-ups are ENCORE_WL_THEORY / ENCORE_WL_AUDIT / ENCORE_TRAIL_CAP (DL 781).

## 1 · Per half-year (today's exit)
| half | N | WR | avg % | w/o best | median | best | %/day | max DD |
|---|---|---|---|---|---|---|---|---|
| 2022-H1 | 8 | 75% | +15.03 | +6.97 | +6.23 | +71.5 | +0.420 | −3.8 |
| 2022-H2 | 8 | 38% | +4.52 | −1.56 | −8.53 | +47.1 | +0.138 | −11.1 |
| 2023-H1 | 4 | 50% | +7.74 | −1.60 | +2.63 | +35.7 | +0.231 | −4.8 |
| 2023-H2 | 13 | 62% | +7.97 | +4.66 | +7.76 | +47.6 | +0.330 | −9.3 |
| 2024-H1 | 9 | 56% | +8.38 | +2.60 | +1.28 | +54.6 | +0.293 | −12.0 |
| 2024-H2 | 7 | 14% | −4.85 | −7.56 | −7.51 | +11.4 | −0.125 | −20.3 |
| 2025-H1 | 22 | 27% | −0.02 | −3.77 | −6.38 | +78.7 | −0.082 | −31.1 |
| 2025-H2 | 40 | 45% | +8.99 | +6.05 | −2.81 | +123.7 | +0.995 | −26.9 |
| 2026-H1 | 26 | 27% | +12.61 | +6.37 | −8.18 | +168.5 | +0.799 | −39.4 |
| 2026-H2 | 21 | 38% | +27.75 | +16.06 | −9.33 | +261.7 | +1.786 | −21.4 |
%/day at 0.5 × 5× over each half's own first → last trade day.

## 2 · BTC daily regime (BTCUSDT futures 1d, EMA50 > EMA200 on the last closed candle before entry)
| set | regime | N | WR | avg | median | giants ≥ +30 | ≥ +100 | w/o best 3 |
|---|---|---|---|---|---|---|---|---|
| 2025-26 | BULL | 55 | 40% | +14.01 | −7.31 | 9 (16%) | 3 | +4.59 |
| 2025-26 | BEAR | 54 | 31% | +9.25 | −7.73 | 9 (17%) | 2 | +1.69 |
| 2021-24 | BULL | 32 | 50% | +5.71 | −0.27 | 4 (12%) | 0 | +1.54 |
| 2021-24 | BEAR | 17 | 53% | +8.81 | +3.25 | 3 (18%) | 0 | +0.07 |
Share of BULL entries per half: 2022-H1/H2 0 % · 2023-H1 100 % · 2023-H2 92 % · 2024-H1/H2 100 % · 2025-H1 100 % · 2025-H2 57 % · 2026-H1 0 % · 2026-H2 48 %.
Exit cells by regime (avg %, 2025-26 / 2021-24): today BULL +14.01 / +5.71 · BEAR +9.25 / +8.81; 7×ATR BULL +18.00 / +3.16 · BEAR +6.33 / +6.03; 3×ATR BULL +11.83 / +2.92 · BEAR +5.26 / +9.08; TP+30 BULL +5.69 / +6.83 · BEAR +2.84 / +8.78; TP+100 BULL +11.95 / +5.71 · BEAR +9.87 / +13.82; SPA2 BULL +8.61 / +6.63 · BEAR +8.85 / +13.06 → no regime-conditional exit consistent across both eras.
Regime changes of BTC's daily EMA50/200 cross since 2022-01-01: 8 (i.e. ≈ 4 stretches per side over the whole span; inside 2025-26 alone 2 bull + 1 bear, inside 2021-24 2 + 2 — the theory study's count).

## 3 · Regime × variable 2D (9 available entry variables: R, taker24h, vol24_7d, usd24, vs_vwap, hours HT→re-buy, BTC / ETH 24 h move, market volume ratio; cut = 2025-26 median; 4 boxes each)
Statistic = the smaller of the two eras' gaps (box avg − rest avg, capped +100), min 6 per era per box; null = 500 within-era shuffles of the outcomes, max over all boxes.
Best box: BEAR × vol24_7d ≤ 1.34 — 39 fills · avg +1.78 · 4 giants of 25 · 2025-26 +2.22 / 2021-24 −0.63 vs rest ≈ +10 → observed 8.44 vs null 95th pct 12.67 → **p 0.386**. Era flips: BULL × usd24 ≤ 2.5e8 +18.19 / −0.29 · BEAR × btc_off24 > −0.99 −1.36 / +17.26.

## 4 · Exits by the coin's 1h ATR at entry (terciles fixed on 2025-26: 4.23 / 5.83 %)
| era | ATR group | N | WR | giants | 5×ATR distance (median) | today | 3×ATR | 4×ATR | 6×ATR | 7×ATR | TP+100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-26 | calm | 37 | 41% | 4 | 19% | +7.0 | +7.0 | +9.1 | +9.6 | +9.8 | +8.8 |
| 2025-26 | mid | 36 | 39% | 8 | 24% | +11.3 | +8.0 | +8.4 | +8.4 | +7.0 | +13.7 |
| 2025-26 | high | 36 | 28% | 6 | 38% | +6.7 | +8.4 | +8.7 | +6.0 | +4.4 | +9.7 |
| 2021-24 | calm | 38 | 53% | 5 | 17% | +5.6 | +4.3 | +5.7 | +4.7 | +3.2 | +7.0 |
| 2021-24 | mid | 7 | 57% | 2 | 26% | +18.2 | +12.7 | +15.9 | +14.8 | +13.1 | +22.2 |
| 2021-24 | high | 4 | 25% | 0 | 32% | −2.2 | −1.4 | −2.1 | −1.4 | −2.4 | −2.2 |
How today's exit closes (share of trades): calm stop 29 % / trail 64 % / fade 5 % · mid 47 / 37 / 14 · high 70 / 25 / 5. → motivated the pre-registered cap study (ENCORE_TRAIL_CAP, all fail).
