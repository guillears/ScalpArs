# DIST exit parity — does the backtest model the exit like real time? (2026-12-14, research only, no bot / config change)

**Question (operator 12-14):** "In DIST I want to see the different exit strategies — I still think the backtest might be wrong and might not capture the real-time exit the same as the current batch." Pre-registration: `reports/DIST_EXIT_PARITY_2026-12-14_PREREG.md` (written before any variant outcome). Script `scripts/DIST_EXIT_PARITY_2026-12-14.py`; per-fill rows `reports/DIST_EXIT_PARITY_2026-12-14_data/` (`batch_fills.csv`, `bt_fills.csv.gz`).

**Prior work re-used, not repeated:** DL 726 (B29 parity: the backtest chain re-run on the batch, booked live vs 5m backtest, 12 matched fills −1.62 vs −1.74 — it never walked each exit variant at each resolution) · `scout_dist_tp_shadow.walk_x` (the booked-parity walk) · `unified_short_build.exits` / `dist_exit_sim.sim_trade` conventions (re-implemented in one walker and checked against the backtest file exactly) · verdicts already on file for single variants: TP 4 / 5 (DL 728 / 732: 0 / 7 half-years), quick TP (DL 721), trail (DL 645 / 647), TP by state (DL 730). NEW here: every variant walked at three resolutions on the same futures trades, and the same variants on the 1,493 backtest fills at 1m and 5m.

## Method

- **Data — one source for all three resolutions:** Binance USDⓈ-M FUTURES aggTrades (data.binance.vision daily files; fapi aggTrades for 12-14 00:00 → 01:40, 44 fapi requests in all, weight header read), from the 5m bar holding each fill to fill + 24 h 10 min; 26,518,362 trades for the 25 fills, every window complete. 1m and 5m bars are BUILT FROM THESE TRADES. Check vs fapi 1m klines (5 fills × 240 bars): highs and closes identical; 5 samples max rel. diff 0.13 % (a few bar OPENS differ — trade order inside one ms — and 1 low of 1,200; immaterial to a level walk). Never spot.
- **Walk conventions:** ticks = every trade from the fill second, stop when a trade ≥ the stop (exit at that trade), TP when a trade ≤ line − 1 tick (books the line). 1m / 5m = the BACKTEST convention (`unified_short_build.exits`): stop checked first on the high (exit max(open, stop)), then TP on the low ≤ line − 1 tick, a bar touching both = STOP; BE / trail stops from the best low of EARLIER bars; time exit = close of the last bar opening before the hold ends. Bars are ANCHORED at the fill second (bar k = [fill + k·step, fill + (k+1)·step)), exactly as the backtest's bars start at its entry (the bar open). **Deviation from the pre-registration, disclosed:** the pre-registered bars CONTAINING the fill hold prints from the seconds BEFORE the fill; walked from the real fill price they stopped 2 kept fills (ROBO, CKB) at the 4 % stop (V9) on prints before the fill — fills already ~4 % below the 15m close — and stretched V4's 5-minute window to the next whole bar. The backtest never sees pre-entry prints (it enters at its bar open), so the anchored form is the faithful one; the pre-registered form is shown as a sensitivity table under ②.
- **Costs (same for all three):** real fill price, −0.05 entry fee, exit maker 0.02 (TP) or taker 0.05 + 0.10 slip (stop / BE / trail / time), + real funding (fapi fundingRate between fill and the variant's exit). Backtest: its own model (bar open + 0.10 entry slip, same fees / exit slip, its funding source).
- **Variants:** V0 today Exit B · V1 TP 4 · V2 TP 5 · V3 TP 7 · V4 quick TP +4 % ≤ 5 min · V5 BE after +3 % · V6 trail arm 4 / 2 % · V7 time stop 12 h · V8 time stop 4 h · V9 stop 4 % fixed · V10 stop 8 % fixed. Exit B = TP min(20 × ATR, 10) / stop min(1.5 × ATR, 6) / 24 h; every real fill's own TP was 10 %.

## ① Validation

| check | result |
|---|---|
| backtest walker = the backtest file (1,493 kept fills, 5m) | exit kind 1493 / 1,493 · gross % within 0.01 on 1493 / 1,493 · net within 0.01 on 1484 / 1,493 (9 differ only in funding: the trades file's funding source / cap) |
| tick walk (V0) vs booked — ALL 25 | same outcome 25 / 25 · |walk − booked| ≤ 0.5 on 25 / 25 · median |diff| 0.05 · max 0.40 |
| tick walk (V0) vs booked — KEPT 21 | same outcome 21 / 21 · |walk − booked| ≤ 0.5 on 21 / 21 · median |diff| 0.04 · max 0.27 |
| `walk_x` 1m (scout convention) vs booked — ALL 25 | same outcome 25 / 25 · |walk − booked| ≤ 0.5 on 25 / 25 · median |diff| 0.06 · max 0.40 |
| `walk_x` 1m (scout convention) vs booked — KEPT 21 | same outcome 21 / 21 · |walk − booked| ≤ 0.5 on 21 / 21 · median |diff| 0.05 · max 0.27 |
| tick-walk exit time vs booked close | median -0 s · |Δt| ≤ 60 s on 25 / 25 · max |Δt| 2 s |

Every booked outcome is reproduced (7 TP · 18 stops). The level differences are the stop slip: the walk books stop + 0.10 slip + 0.10 fees (−6.20 at a 6 % stop); paper booked its own polled exit price (−5.97 … −6.26), and EVAA's booked % carries −0.07 funding the walk prices separately — the largest |diff| (EVAA 0.40, VANA 0.27) are paper stop fills a little better than the model. Parity holds; the variant numbers below use this walker.

## ② The same exits at three resolutions on the same futures trades (real fills)

Pre-registered tolerance: |mean(tick − 5m)| ≤ 0.30 %/fill = FAITHFUL (✅). Outcome change = the exit kind differs (e.g. TP ↔ STOP, TRAIL ↔ STOP).

### KEPT 21 (decides)

| variant | ticks N · WR · avg · Σ | 1m N · WR · avg · Σ | 5m (BT conv.) N · WR · avg · Σ | gap tick − 5m (mean) | gap 1m − 5m | outcome changes tick↔5m · 1m↔5m |
|---|---|---|---|---|---|---|
| V0 today Exit B | 21 · 38 % · +0.32 · +6.8 | 21 · 38 % · +0.33 · +7.0 | 21 · 38 % · +0.33 · +7.0 | -0.01 ✅ | +0.00 | 0 · 0 |
| V1 TP 4 | 21 · 62 % · +0.38 · +8.1 | 21 · 62 % · +0.39 · +8.3 | 21 · 62 % · +0.39 · +8.3 | -0.01 ✅ | +0.00 | 0 · 0 |
| V2 TP 5 | 21 · 52 % · -0.07 · -1.5 | 21 · 52 % · -0.06 · -1.3 | 21 · 52 % · -0.06 · -1.3 | -0.01 ✅ | +0.00 | 0 · 0 |
| V3 TP 7 | 21 · 43 % · -0.19 · -4.0 | 21 · 43 % · -0.18 · -3.7 | 21 · 43 % · -0.18 · -3.7 | -0.01 ✅ | +0.00 | 0 · 0 |
| V4 quick TP +4 % ≤ 5 min | 21 · 43 % · +0.80 · +16.8 | 21 · 43 % · +0.81 · +17.1 | 21 · 43 % · +0.81 · +17.1 | -0.01 ✅ | +0.00 | 0 · 0 |
| V5 BE after +3 % | 21 · 14 % · -0.25 · -5.3 | 21 · 14 % · -0.24 · -4.9 | 21 · 19 % · +0.04 · +0.8 | -0.29 ✅ | -0.27 | 1 · 1 |
| V6 trail arm 4 / 2 % | 21 · 62 % · -0.06 · -1.4 | 21 · 62 % · +0.11 · +2.2 | 21 · 52 % · -0.30 · -6.4 | +0.24 ✅ | +0.41 | 1 · 0 |
| V7 time stop 12 h | 21 · 38 % · +0.27 · +5.6 | 21 · 38 % · +0.28 · +5.9 | 21 · 38 % · +0.28 · +5.9 | -0.01 ✅ | +0.00 | 0 · 0 |
| V8 time stop 4 h | 21 · 48 % · +0.63 · +13.1 | 21 · 48 % · +0.64 · +13.4 | 21 · 48 % · +0.64 · +13.4 | -0.01 ✅ | +0.00 | 0 · 0 |
| V9 stop 4 % fixed | 21 · 33 % · +0.44 · +9.3 | 21 · 33 % · +0.46 · +9.7 | 21 · 33 % · +0.46 · +9.7 | -0.02 ✅ | +0.00 | 0 · 0 |
| V10 stop 8 % fixed | 21 · 38 % · -1.38 · -28.9 | 21 · 38 % · -1.36 · -28.7 | 21 · 38 % · -1.36 · -28.7 | -0.01 ✅ | +0.00 | 0 · 0 |

### ALL 25

| variant | ticks N · WR · avg · Σ | 1m N · WR · avg · Σ | 5m (BT conv.) N · WR · avg · Σ | gap tick − 5m (mean) | gap 1m − 5m | outcome changes tick↔5m · 1m↔5m |
|---|---|---|---|---|---|---|
| V0 today Exit B | 25 · 32 % · -0.67 · -16.7 | 25 · 32 % · -0.65 · -16.3 | 25 · 32 % · -0.65 · -16.3 | -0.01 ✅ | +0.00 | 0 · 0 |
| V1 TP 4 | 25 · 56 % · -0.27 · -6.7 | 25 · 56 % · -0.26 · -6.4 | 25 · 56 % · -0.26 · -6.4 | -0.01 ✅ | +0.00 | 0 · 0 |
| V2 TP 5 | 25 · 44 % · -1.00 · -25.0 | 25 · 44 % · -0.99 · -24.7 | 25 · 44 % · -0.99 · -24.7 | -0.01 ✅ | +0.00 | 0 · 0 |
| V3 TP 7 | 25 · 36 % · -1.10 · -27.4 | 25 · 36 % · -1.08 · -27.1 | 25 · 36 % · -1.08 · -27.1 | -0.01 ✅ | +0.00 | 0 · 0 |
| V4 quick TP +4 % ≤ 5 min | 25 · 36 % · -0.26 · -6.6 | 25 · 36 % · -0.25 · -6.3 | 25 · 36 % · -0.25 · -6.3 | -0.01 ✅ | +0.00 | 0 · 0 |
| V5 BE after +3 % | 25 · 12 % · -0.96 · -24.1 | 25 · 12 % · -0.95 · -23.7 | 25 · 16 % · -0.72 · -18.0 | -0.25 ✅ | -0.23 | 1 · 1 |
| V6 trail arm 4 / 2 % | 25 · 56 % · -0.71 · -17.7 | 25 · 56 % · -0.56 · -14.1 | 25 · 48 % · -0.91 · -22.6 | +0.20 ✅ | +0.34 | 1 · 0 |
| V7 time stop 12 h | 25 · 32 % · -0.71 · -17.8 | 25 · 32 % · -0.70 · -17.5 | 25 · 32 % · -0.70 · -17.5 | -0.01 ✅ | +0.00 | 0 · 0 |
| V8 time stop 4 h | 25 · 40 % · -0.41 · -10.3 | 25 · 40 % · -0.40 · -10.0 | 25 · 40 % · -0.40 · -10.0 | -0.01 ✅ | +0.00 | 0 · 0 |
| V9 stop 4 % fixed | 25 · 28 % · -0.30 · -7.5 | 25 · 28 % · -0.28 · -7.0 | 25 · 28 % · -0.28 · -7.0 | -0.02 ✅ | +0.00 | 0 · 0 |
| V10 stop 8 % fixed | 25 · 36 % · -1.74 · -43.5 | 25 · 36 % · -1.73 · -43.2 | 25 · 36 % · -1.73 · -43.2 | -0.01 ✅ | +0.00 | 0 · 0 |

### Sensitivity — the pre-registered bars CONTAINING the fill (KEPT 21)

| variant | tick − 1m (containing) | tick − 5m (containing) | outcome changes tick↔5m |
|---|---|---|---|
| V0 today Exit B | -0.01 | -0.01 | 0 |
| V1 TP 4 | -0.01 | -0.01 | 0 |
| V2 TP 5 | -0.01 | -0.01 | 0 |
| V3 TP 7 | -0.01 | -0.01 | 0 |
| V4 quick TP +4 % ≤ 5 min | +0.27 | +0.63 | 5 |
| V5 BE after +3 % | -0.01 | -0.44 | 1 |
| V6 trail arm 4 / 2 % | -0.08 | +0.28 | 1 |
| V7 time stop 12 h | -0.03 | -0.02 | 0 |
| V8 time stop 4 h | -0.02 | +0.04 | 0 |
| V9 stop 4 % fixed | +1.33 | +1.33 | 2 |
| V10 stop 8 % fixed | -0.01 | -0.01 | 0 |

## ③ Does the 5m backtest convention RANK the exits like ticks?

Pre-registered: Spearman ρ ≥ 0.80 AND the sign of Δ vs V0 agrees on ≥ 9 of 10 variants.

| comparison | Spearman ρ | Δ-vs-V0 sign agreement | order (best → worst) |
|---|---|---|---|
| KEPT 21: ticks vs 5m | 0.92 ✅ | 10 / 10 ✅ | V4 > V8 > V9 > V1 > V0 > V7 > V6 > V2 > V3 > V5 > V10 vs V4 > V8 > V9 > V1 > V0 > V7 > V5 > V2 > V3 > V6 > V10 |
| KEPT 21: ticks vs 1m | 1.00 ✅ | 10 / 10 ✅ | V4 > V8 > V9 > V1 > V0 > V7 > V6 > V2 > V3 > V5 > V10 vs V4 > V8 > V9 > V1 > V0 > V7 > V6 > V2 > V3 > V5 > V10 |
| ALL 25: ticks vs 5m | 0.97 ✅ | 10 / 10 ✅ | V4 > V1 > V9 > V8 > V0 > V6 > V7 > V5 > V2 > V3 > V10 vs V4 > V1 > V9 > V8 > V0 > V7 > V5 > V6 > V2 > V3 > V10 |
| BACKTEST 1,493 fills: 1m vs 5m | 0.99 ✅ | 10 / 10 ✅ | V0 > V7 > V10 > V4 > V8 > V3 > V9 > V2 > V5 > V1 > V6 vs V0 > V10 > V7 > V4 > V8 > V3 > V9 > V2 > V5 > V1 > V6 |

### Backtest 1,493 fills — the same variants on 1m vs 5m (big-N resolution check, backtest cost model)

| variant | 1m WR · avg | 5m WR · avg | gap 1m − 5m (mean) | fills changing outcome |
|---|---|---|---|---|
| V0 today Exit B | 43 % · +1.00 | 43 % · +0.98 | +0.02 ✅ | 3 (0.2 %) |
| V1 TP 4 | 60 % · +0.46 | 60 % · +0.42 | +0.04 ✅ | 8 (0.5 %) |
| V2 TP 5 | 56 % · +0.63 | 56 % · +0.61 | +0.02 ✅ | 5 (0.3 %) |
| V3 TP 7 | 48 % · +0.72 | 48 % · +0.72 | +0.01 ✅ | 3 (0.2 %) |
| V4 quick TP +4 % ≤ 5 min | 48 % · +0.85 | 48 % · +0.81 | +0.04 ✅ | 7 (0.5 %) |
| V5 BE after +3 % | 25 % · +0.63 | 26 % · +0.59 | +0.04 ✅ | 30 (2.0 %) |
| V6 trail arm 4 / 2 % | 60 % · +0.41 | 58 % · +0.41 | -0.00 ✅ | 44 (2.9 %) |
| V7 time stop 12 h | 44 % · +0.91 | 44 % · +0.89 | +0.02 ✅ | 3 (0.2 %) |
| V8 time stop 4 h | 48 % · +0.79 | 47 % · +0.76 | +0.02 ✅ | 2 (0.1 %) |
| V9 stop 4 % fixed | 39 % · +0.69 | 39 % · +0.68 | +0.02 ✅ | 3 (0.2 %) |
| V10 stop 8 % fixed | 54 % · +0.90 | 54 % · +0.89 | +0.01 ✅ | 4 (0.3 %) |

(0 of 1,493 fills lack a full 1m path in the DIST_EXIT caches and are out of this table only.)

## ④ Before → after vs today's Exit B (V0)

### Current batch — ticks, KEPT 21 (11-18 → 12-14, 27 calendar days, one size X = 0.609, r_d = Σ net × X / 100 on the exit day)

| variant | Σ % (V0 → var) | avg %/fill | Δ Σ | Δ / fill (95 % day-block CI) | leave-one-out Δ / fill | losers saved · winners cut (Σ Δ) | DCR %/day V0 → var | max DD % V0 → var |
|---|---|---|---|---|---|---|---|---|
| V1 TP 4 | +6.8 → +8.1 | +0.32 → +0.38 | +1.3 | +0.06 (-1.98 … +2.18) | -0.44 … +0.37 | +48.3 · -47.0 | +0.07 → +0.16 | -17.3 → -8.9 |
| V2 TP 5 | +6.8 → -1.5 | +0.32 → -0.07 | -8.3 | -0.40 (-2.06 … +1.65) | -0.97 … -0.16 | +31.1 · -39.4 | +0.07 → -0.07 | -17.3 → -10.6 |
| V3 TP 7 | +6.8 → -4.0 | +0.32 → -0.19 | -10.7 | -0.51 (-1.58 … +1.03) | -1.20 … -0.39 | +13.2 · -23.9 | +0.07 → -0.14 | -17.3 → -20.1 |
| V4 quick TP +4 % ≤ 5 min | +6.8 → +16.8 | +0.32 → +0.80 | +10.1 | +0.48 (+0.00 … +1.44) | +0.00 … +0.50 | +10.1 · +0.0 | +0.07 → +0.31 | -17.3 → -15.7 |
| V5 BE after +3 % | +6.8 → -5.3 | +0.32 → -0.25 | -12.0 | -0.57 (-2.61 … +1.25) | -0.90 … -0.09 | +37.8 · -49.8 | +0.07 → -0.14 | -17.3 → -7.3 |
| V6 trail arm 4 / 2 % | +6.8 → -1.4 | +0.32 → -0.06 | -8.1 | -0.39 (-2.13 … +1.58) | -0.86 … -0.01 | +41.2 · -49.4 | +0.07 → -0.06 | -17.3 → -8.9 |
| V7 time stop 12 h | +6.8 → +5.6 | +0.32 → +0.27 | -1.2 | -0.06 (-0.15 … +0.00) | -0.06 … +0.00 | +0.0 · -1.2 | +0.07 → +0.05 | -17.3 → -17.3 |
| V8 time stop 4 h | +6.8 → +13.1 | +0.32 → +0.63 | +6.4 | +0.30 (-0.71 … +1.74) | -0.06 … +0.67 | +14.5 · -8.1 | +0.07 → +0.23 | -17.3 → -13.4 |
| V9 stop 4 % fixed | +6.8 → +9.3 | +0.32 → +0.44 | +2.5 | +0.12 (-1.67 … +1.00) | +0.03 … +0.82 | +16.3 · -13.8 | +0.07 → +0.15 | -17.3 → -12.3 |
| V10 stop 8 % fixed | +6.8 → -28.9 | +0.32 → -1.38 | -35.7 | -1.70 (-2.27 … -1.04) | -1.78 … -1.57 | -35.7 · +0.0 | +0.07 → -0.76 | -17.3 → -29.7 |

ALL 25 (ticks): V1 Δ Σ +10.0 · V2 Δ Σ -8.3 · V3 Δ Σ -10.7 · V4 Δ Σ +10.1 · V5 Δ Σ -7.4 · V6 Δ Σ -1.0 · V7 Δ Σ -1.2 · V8 Δ Σ +6.4 · V9 Δ Σ +9.2 · V10 Δ Σ -26.8 (V0 Σ -16.7).

### Backtest — 1,493 kept fills (today's stack), 2023-07 → 2026-11-18, 1m path (pre-registered decider), 5m beside

| variant | 1m avg %/fill V0 → var | Δ / fill 1m | 5m Δ / fill | half-years beating V0 (1m) | DCR %/day V0 → var (1m) | max DD % V0 → var |
|---|---|---|---|---|---|---|
| V1 TP 4 | +1.00 → +0.46 | -0.54 | -0.56 | 0 / 7 | +0.618 → +0.297 | -54.8 → -32.3 |
| V2 TP 5 | +1.00 → +0.63 | -0.37 | -0.37 | 0 / 7 | +0.618 → +0.410 | -54.8 → -34.8 |
| V3 TP 7 | +1.00 → +0.72 | -0.27 | -0.26 | 1 / 7 | +0.618 → +0.454 | -54.8 → -40.5 |
| V4 quick TP +4 % ≤ 5 min | +1.00 → +0.85 | -0.15 | -0.17 | 2 / 7 | +0.618 → +0.535 | -54.8 → -63.3 |
| V5 BE after +3 % | +1.00 → +0.63 | -0.37 | -0.39 | 0 / 7 | +0.618 → +0.394 | -54.8 → -37.5 |
| V6 trail arm 4 / 2 % | +1.00 → +0.41 | -0.59 | -0.57 | 0 / 7 | +0.618 → +0.252 | -54.8 → -42.5 |
| V7 time stop 12 h | +1.00 → +0.91 | -0.09 | -0.09 | 1 / 7 | +0.618 → +0.559 | -54.8 → -46.8 |
| V8 time stop 4 h | +1.00 → +0.79 | -0.21 | -0.21 | 1 / 7 | +0.618 → +0.489 | -54.8 → -46.6 |
| V9 stop 4 % fixed | +1.00 → +0.69 | -0.31 | -0.30 | 1 / 7 | +0.618 → +0.415 | -54.8 → -39.5 |
| V10 stop 8 % fixed | +1.00 → +0.90 | -0.09 | -0.09 | 3 / 7 | +0.618 → +0.490 | -54.8 → -73.1 |

## ⑤ Verdict

- **Level:** 11 of 11 variants within the pre-registered ±0.30 %/fill tick − 5m tolerance on KEPT 21.
- **Ranking:** ticks vs 5m ρ 0.92, Δ-sign agreement 10 / 10; backtest 1m vs 5m ρ 0.99, 10 / 10.
- **Beats Exit B on BOTH (batch ticks Δ Σ > 0 ∧ backtest 1m Δ > 0 ∧ ≥ 5 / 7 half-years):** none.

**What it means.**
- **The backtest's exit modelling is faithful for DIST.** On the real fills, the 5m backtest convention lands within 0.02 %/fill of the tick walk for every fixed-level exit (V0–V3, V7–V10: identical outcomes on every fill). The only places resolution matters are the exits that react INSIDE a bar — breakeven (V5) and trail (V6): one fill each flips (a +3 % / +4 % move and the round trip back inside one 5m bar), −0.29 / +0.24 %/fill at N 21, inside the tolerance; on 1,493 backtest fills 1m vs 5m these flip 2.0 % / 2.9 % of fills and move the average by ≤ 0.04. The ranking of the 11 exits is the same on ticks and on 5m (ρ 0.92, all 10 signs vs Exit B agree), and the same on 1m and 5m over the whole backtest (ρ 0.99).
- **Live (paper) books the exit the backtest models:** 25 / 25 same outcome, exit time within 2 s, level within 0.5 on every fill (the difference is the paper stop fill vs the model's +0.10 slip). The batch's weak result (+0.32 %/fill kept vs the backtest's +1.00) is NOT an exit-modelling gap — the backtest convention gives the batch's own fills +0.33 — it is the period (DL 726 / 750: the backtest reads these days as badly).
- **No exit beats Exit B on both.** Four variants are better in the batch (V4 quick TP +0.48, V8 4 h time stop +0.30, V9 4 % stop +0.12, V1 TP 4 +0.06 %/fill — every CI crosses or touches 0, N 21) and every one of them is worse over the backtest (−0.15 … −0.54 %/fill, 0–2 of 7 half-years). V4 is the DL 721 rule, built on this batch's first 17 fills (in-sample) and already running as the DIST_QUICK_TP observe line — its forward read continues there. TP 4 is the DL 728 DIST_TP4_SHADOW line (DL 732: 0 / 7). **Keep Exit B; no change.** Re-open trigger: the DL 721 / 728 observe lines reaching their frozen reads, or a new exit idea that reacts inside a bar (the only kind the 5m backtest can mis-price — read it on 1m).
