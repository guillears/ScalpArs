# THEORY6 ① + ⑤ — thesis-invalidation exits for DIST and EXH (2026-12-14, research only, no bot / config change)

**Question (operator 12-14):** "can we re study the exit in DIST and in EXH please! the gave up was massive!" — B30 give-back losers DIST 11 · −$2,801, EXH 24 · −$6,006 as traded. Theory (pre-registered, `reports/THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md` §2 ① / ⑤, committed before any outcome): exit when a CLOSED 15m bar says the trade's thesis is broken, instead of waiting for the price stop. Script `scripts/THEORY6_EXITS_2026-12-14.py`; per-fill rows `reports/THEORY6_EXITS_2026-12-14_data/` (batch_fills.csv, bt_dist.csv.gz, bt_exh.csv.gz).

**Prior-study check (DL 623):** PREREG §0 — DIST exits by price distance / timer / trail / BE / order flow (DL 721–733, 746, 752) and EXH lower TP / lock / BE (726, 732) are refuted; none keyed the exit to the signal candle or to RSI re-asserting. New here: the three DIST and three EXH thesis exits, nothing else.

## Method

- **Variants (frozen):** DIST — **R-OPEN** a 15m close > the signal candle's open · **R-MID** a 15m close > (O + C) / 2 · **R-OPEN-1H** R-OPEN with no exit on the first 4 bars after the signal bar. EXH — **H-HIGH** a 15m close > the signal bar's high · **H-RSI** 15m RSI(14) closes back > 70 · **H-HIGH-1H** H-HIGH with no exit on the first 4 bars. Exit at that 15m close, taker + slip. Benchmarks: DIST Exit B (TP min(20 × ATR, 10) maker / stop min(1.5 × ATR, 6) / 24 h), EXH today (TP min(20 × ATR, 7) / SL min(1.5 × ATR, 6) / 24 h); TP / stop / 24 h unchanged in every variant.
- **Signal bar:** the 15m bar whose close fired the signal. Real fills: the bar closing at floor(fill time, 15 min) (every DIST fill opens 10–81 s, every EXH fill 11–69 s after a 15m close); its O / H / L / C from fapi 15m klines. Backtest: the bar closing at entry_ms (all on 15m boundaries) — DIST from the backtest's 5m source (3 × 5m), EXH from its 1m path. "First 4 bars" = the 15m closes at +15 … +60 min after the signal close; first eligible close +75 min.
- **Within a bar:** stop (high) → TP (low) → the 15m-close check (the close is the bar's last print). A 15m close is read on the 1m (or 5m) bar whose close is a 15m boundary. RSI = services/exhaustion.rsi (Wilder, d prepended 0, EWM α 1/14) on 15m closes — real fills: fapi 15m klines from signal − 75 h (≈ 300 warm-up bars); backtest: 15m bars built from the futures 1m cache from entry − 48 h (≈ 190 warm-up bars; (13/14)^190 ≈ 10⁻⁶ seed weight), missing 15m bars flat at the previous close.
- **Walkers (re-used, each reproduced exactly before any variant):** real fills — `scout_dist_tp_shadow.walk_x` (1m from the minute after the fill, real fill price, own stop first, maker TP ≥ 0.05 % through, 24 h, fill's modelled slip ≥ 0.10 on a taker exit, entry leg per DL 584) + fapi fundingRate between fill and exit. DIST backtest — the DL 752 walker (bar open + 0.10 entry slip, fees 0.05 / maker 0.02 / taker 0.05 + 0.10, its funding source). EXH backtest — the B29 walker behind `bt_tp_state.w7` (TP books tp − 0.065, stop / time / invalidation −0.19, no funding — as w7). 5m convention = the same walker on clock 5m bars.
- **Cohorts:** A = B30 real fills 11-18 → 12-14 (**IN-SAMPLE**: the give-back that motivated the study came from them), today's stack kept (B30_TODAY_STACK blk empty: DIST 21, EXH 53) and ALL as traded (25 / 66). B = backtest (decides): DIST 1,493 kept (2023-07 → 2026-11-18), EXH 1,672 (today's exit + filters − CROWDED, full 24 h of 1m before entry; 2024 → 2026-11). One size X = 0.609, r_d = Σ net × X / 100 on the UTC exit day, every calendar day. CI = two-sided 95 % day-cluster bootstrap (4,000, seed 14). Saved = a loser the exit closed at a smaller loss; cut = a winner the exit closed for less; 'live-stopped' = the benchmark exit is the stop.

## Validation / parity

| check | result |
|---|---|
| DIST ALL 25: today-walk (1m) vs booked | median |Δ| 0.06 · max 0.40 · ≤ 0.5 on 25 / 25 · same outcome 25 / 25 |
| DIST KEPT 21: today-walk (1m) vs booked | median |Δ| 0.05 · max 0.27 · ≤ 0.5 on 21 / 21 · same outcome 21 / 21 |
| DIST: extended walker with no invalidation = `walk_x` | 25 / 25 identical |
| EXH ALL 66: today-walk (1m) vs booked | median |Δ| 0.05 · max 12.92 · ≤ 0.5 on 57 / 66 · same outcome 64 / 66 |
| EXH KEPT 53: today-walk (1m) vs booked | median |Δ| 0.03 · max 12.92 · ≤ 0.5 on 46 / 53 · same outcome 52 / 53 |
| EXH: extended walker with no invalidation = `walk_x` | 66 / 66 identical |
| EXH fills stamped TP ≤ 7 (today's exit era, 57 of 66): today-walk vs booked | median |Δ| 0.04 · max 1.34 · ≤ 0.5 on 54 / 57 — the larger EXH gaps are the 9 TP-10 / TP-5-era fills walked at TODAY's TP 7 by design (booked +9.96 → +6.93; RARE / ENSO reached −7 % then stopped under TP 10) and 3 paper stop fills booked better than the model's stop + slip |
| DIST signal candle: (C / O − 1) from klines vs the `entry_dist_bar_ret_pct` stamp | median |Δ| 0.000 pts · max 0.078 (25 fills) |
| EXH signal bar: our RSI(14) vs the `entry_exh_rsi` stamp | median |Δ| 0.00 · max 0.00 · cross (prev > 70 ≥ now) on 66 / 66 |
| DIST backtest: base walk = DL 752 V0 | 1m 1493 / 1493 · 5m 1493 / 1493 identical · signal candle read on 1493 / 1493 |
| EXH backtest: base walk = `bt_tp_state.w7` | 1672 / 1672 within 0.005 (priced 1672 / 1672) · signal cross (prev > 70 ≥ now) on our RSI 1671 / 1672 |

## A · Current batch B30 real fills 11-18 → 12-14 (IN-SAMPLE — shown, never decides alone)

1m walk (walk_x convention + funding); 27 calendar days; one size X = 0.609.

### DIST

#### DIST — today's stack KEPT (21 fills), 1m

| variant | before N · WR · avg · TOTAL % | after N · WR · avg · TOTAL % | Δ / fill (95 % day CI) | Σ Δ · without best 5 % | DCR %/day | max DD % | worst day % | fired · saved (n, Σ) · cut (n, Σ) · other | live-stopped: earlier (n, Σ) · deeper | untouched Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| R-OPEN | 21 · 38 % · +0.33 · +7.0 | 21 · 33 % · -0.12 · -2.6 | -0.46 (-1.58 … +0.21) | -9.6 · -11.5 | +0.080 → -0.138 | -17.2 → -16.8 | -7.5 → -7.5 | 3 · 2, +1.9 · 1, -11.5 · 0, +0.0 | 2, +1.9 · 0, +0.0 | max 0e+00 on 18 |
| R-MID | 21 · 38 % · +0.33 · +7.0 | 21 · 33 % · +0.19 · +3.9 | -0.15 (-0.91 … +0.37) | -3.1 · -9.1 | +0.080 → +0.014 | -17.2 → -15.8 | -7.5 → -7.5 | 6 · 5, +8.3 · 1, -11.5 · 0, +0.0 | 5, +8.3 · 0, +0.0 | max 0e+00 on 15 |
| R-OPEN-1H | 21 · 38 % · +0.33 · +7.0 | 21 · 38 % · +0.33 · +7.0 | +0.00 (+0.00 … +0.00) | +0.0 · +0.0 | +0.080 → +0.080 | -17.2 → -17.2 | -7.5 → -7.5 | 0 · 0, +0.0 · 0, +0.0 · 0, +0.0 | 0, +0.0 · 0, +0.0 | max 0e+00 on 21 |

#### DIST — ALL as traded (25 fills), 1m

| variant | before N · WR · avg · TOTAL % | after N · WR · avg · TOTAL % | Δ / fill (95 % day CI) | Σ Δ · without best 5 % | DCR %/day | max DD % | worst day % | fired · saved (n, Σ) · cut (n, Σ) · other | live-stopped: earlier (n, Σ) · deeper | untouched Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| R-OPEN | 25 · 32 % · -0.65 · -16.3 | 25 · 28 % · -0.91 · -22.8 | -0.26 (-1.38 … +0.47) | -6.5 · -10.8 | -0.459 → -0.598 | -18.6 → -21.7 | -9.3 → -7.5 | 4 · 3, +5.0 · 1, -11.5 · 0, +0.0 | 3, +5.0 · 0, +0.0 | max 0e+00 on 21 |
| R-MID | 25 · 32 % · -0.65 · -16.3 | 25 · 28 % · -0.65 · -16.3 | -0.00 (-0.73 … +0.55) | -0.0 · -7.6 | -0.459 → -0.447 | -18.6 → -18.4 | -9.3 → -7.5 | 7 · 6, +11.5 · 1, -11.5 · 0, +0.0 | 6, +11.5 · 0, +0.0 | max 0e+00 on 18 |
| R-OPEN-1H | 25 · 32 % · -0.65 · -16.3 | 25 · 32 % · -0.52 · -12.9 | +0.14 (+0.00 … +0.38) | +3.5 · +0.0 | -0.459 → -0.375 | -18.6 → -17.2 | -9.3 → -7.5 | 1 · 1, +3.5 · 0, +0.0 · 0, +0.0 | 1, +3.5 · 0, +0.0 | max 0e+00 on 24 |

5m convention beside (KEPT): R-OPEN Δ / fill -0.46 (Σ -9.6) vs 1m -0.46 · R-MID Δ / fill -0.15 (Σ -3.1) vs 1m -0.15 · R-OPEN-1H Δ / fill +0.00 (Σ +0.0) vs 1m +0.00

### EXH

#### EXH — today's stack KEPT (53 fills), 1m

| variant | before N · WR · avg · TOTAL % | after N · WR · avg · TOTAL % | Δ / fill (95 % day CI) | Σ Δ · without best 5 % | DCR %/day | max DD % | worst day % | fired · saved (n, Σ) · cut (n, Σ) · other | live-stopped: earlier (n, Σ) · deeper | untouched Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| H-HIGH | 53 · 57 % · +1.03 · +54.5 | 53 · 57 % · +1.05 · +55.9 | +0.03 (+0.00 … +0.09) | +1.4 · +0.0 | +1.119 → +1.150 | -15.1 → -15.1 | -10.2 → -10.2 | 1 · 1, +1.4 · 0, +0.0 · 0, +0.0 | 1, +1.4 · 0, +0.0 | max 0e+00 on 52 |
| H-RSI | 53 · 57 % · +1.03 · +54.5 | 53 · 49 % · +0.47 · +24.9 | -0.56 (-1.30 … +0.10) | -29.5 · -36.9 | +1.119 → +0.460 | -15.1 → -16.7 | -10.2 → -10.2 | 9 · 3, +7.4 · 6, -36.9 · 0, +0.0 | 3, +7.4 · 0, +0.0 | max 0e+00 on 44 |
| H-HIGH-1H | 53 · 57 % · +1.03 · +54.5 | 53 · 57 % · +1.03 · +54.5 | +0.00 (+0.00 … +0.00) | +0.0 · +0.0 | +1.119 → +1.119 | -15.1 → -15.1 | -10.2 → -10.2 | 0 · 0, +0.0 · 0, +0.0 · 0, +0.0 | 0, +0.0 · 0, +0.0 | max 0e+00 on 53 |

#### EXH — ALL as traded (66 fills), 1m

| variant | before N · WR · avg · TOTAL % | after N · WR · avg · TOTAL % | Δ / fill (95 % day CI) | Σ Δ · without best 5 % | DCR %/day | max DD % | worst day % | fired · saved (n, Σ) · cut (n, Σ) · other | live-stopped: earlier (n, Σ) · deeper | untouched Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| H-HIGH | 66 · 48 % · +0.12 · +8.0 | 66 · 47 % · +0.03 · +1.7 | -0.10 (-0.39 … +0.06) | -6.3 · -7.8 | -0.024 → -0.167 | -28.6 → -28.0 | -14.1 → -14.1 | 2 · 1, +1.4 · 1, -7.8 · 0, +0.0 | 1, +1.4 · 0, +0.0 | max 0e+00 on 64 |
| H-RSI | 66 · 48 % · +0.12 · +8.0 | 66 · 41 % · -0.41 · -27.3 | -0.53 (-1.16 … -0.02) | -35.3 · -42.7 | -0.024 → -0.807 | -28.6 → -38.0 | -14.1 → -14.1 | 10 · 3, +7.4 · 7, -42.7 · 0, +0.0 | 3, +7.4 · 0, +0.0 | max 0e+00 on 56 |
| H-HIGH-1H | 66 · 48 % · +0.12 · +8.0 | 66 · 48 % · +0.12 · +8.0 | +0.00 (+0.00 … +0.00) | +0.0 · +0.0 | -0.024 → -0.024 | -28.6 → -28.6 | -14.1 → -14.1 | 0 · 0, +0.0 · 0, +0.0 · 0, +0.0 | 0, +0.0 · 0, +0.0 | max 0e+00 on 66 |

5m convention beside (KEPT): H-HIGH Δ / fill +0.03 (Σ +1.4) vs 1m +0.03 · H-RSI Δ / fill -0.56 (Σ -29.6) vs 1m -0.56 · H-HIGH-1H Δ / fill +0.00 (Σ +0.0) vs 1m +0.00

## B · Backtest (decides, PREREG §1 exit pass bar)

### DIST — 1493 fills, 2023-07-01 → 2026-11-17

#### DIST backtest, 1m (decides)

| variant | before N · WR · avg · TOTAL % | after N · WR · avg · TOTAL % | Δ / fill (95 % day CI) | Σ Δ · without best 5 % | DCR %/day | max DD % | worst day % | fired · saved (n, Σ) · cut (n, Σ) · other | live-stopped: earlier (n, Σ) · deeper | untouched Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| R-OPEN | 1493 · 43 % · +1.00 · +1491.4 | 1493 · 40 % · +0.94 · +1398.4 | -0.06 (-0.16 … +0.03) | -93.0 · -335.3 | +0.618 → +0.583 | -54.8 → -53.7 | -21.8 → -21.8 | 198 · 152, +329.4 · 42, -419.4 · 4, -3.0 | 152, +329.4 · 0, +0.0 | max 0e+00 on 1295 |
| R-MID | 1493 · 43 % · +1.00 · +1491.4 | 1493 · 37 % · +0.83 · +1239.5 | -0.17 (-0.31 … -0.04) | -252.0 · -534.6 | +0.618 → +0.511 | -54.8 → -51.6 | -21.8 → -21.8 | 361 · 274, +610.9 · 82, -858.3 · 5, -4.5 | 273, +610.3 · 0, +0.0 | max 0e+00 on 1132 |
| R-OPEN-1H | 1493 · 43 % · +1.00 · +1491.4 | 1493 · 41 % · +0.93 · +1389.6 | -0.07 (-0.14 … -0.00) | -101.9 · -236.2 | +0.618 → +0.575 | -54.8 → -54.6 | -21.8 → -21.8 | 92 · 65, +134.3 · 23, -233.1 · 4, -3.1 | 65, +134.3 · 0, +0.0 | max 0e+00 on 1401 |

#### DIST backtest, 5m convention (beside)

| variant | before N · WR · avg · TOTAL % | after N · WR · avg · TOTAL % | Δ / fill (95 % day CI) | Σ Δ · without best 5 % | DCR %/day | max DD % | worst day % | fired · saved (n, Σ) · cut (n, Σ) · other | live-stopped: earlier (n, Σ) · deeper | untouched Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| R-OPEN | 1493 · 43 % · +0.98 · +1461.0 | 1493 · 40 % · +0.92 · +1368.0 | -0.06 (-0.16 … +0.03) | -93.0 · -335.3 | +0.604 → +0.569 | -58.7 → -56.2 | -21.8 → -21.8 | 198 · 152, +329.4 · 42, -419.4 · 4, -3.0 | 152, +329.4 · 0, +0.0 | max 0e+00 on 1295 |
| R-MID | 1493 · 43 % · +0.98 · +1461.0 | 1493 · 37 % · +0.81 · +1209.0 | -0.17 (-0.31 … -0.04) | -252.0 · -534.6 | +0.604 → +0.498 | -58.7 → -52.0 | -21.8 → -21.8 | 361 · 274, +610.9 · 82, -858.3 · 5, -4.5 | 273, +610.3 · 0, +0.0 | max 0e+00 on 1132 |
| R-OPEN-1H | 1493 · 43 % · +0.98 · +1461.0 | 1493 · 41 % · +0.91 · +1359.1 | -0.07 (-0.14 … -0.00) | -101.9 · -236.2 | +0.604 → +0.561 | -58.7 → -56.8 | -21.8 → -21.8 | 92 · 65, +134.3 · 23, -233.1 · 4, -3.1 | 65, +134.3 · 0, +0.0 | max 0e+00 on 1401 |

#### DIST — per half-year Δ / fill (1m) · N

| variant | 23-H2 | 24-H1 | 24-H2 | 25-H1 | 25-H2 | 26-H1 | 26-H2 | better |
|---|---|---|---|---|---|---|---|---|
| R-OPEN | -0.57 · 95 | -0.23 · 141 | -0.04 · 142 | +0.02 · 175 | -0.01 · 438 | +0.02 · 272 | -0.02 · 230 | 2 / 7 |
| R-MID | -0.87 · 95 | -0.40 · 141 | +0.10 · 142 | -0.02 · 175 | -0.18 · 438 | +0.08 · 272 | -0.28 · 230 | 2 / 7 |
| R-OPEN-1H | -0.39 · 95 | -0.18 · 141 | -0.02 · 142 | +0.01 · 175 | -0.01 · 438 | -0.02 · 272 | -0.11 · 230 | 1 / 7 |

### EXH — 1672 fills, 2024-06-02 → 2026-11-16

#### EXH backtest, 1m (decides)

| variant | before N · WR · avg · TOTAL % | after N · WR · avg · TOTAL % | Δ / fill (95 % day CI) | Σ Δ · without best 5 % | DCR %/day | max DD % | worst day % | fired · saved (n, Σ) · cut (n, Σ) · other | live-stopped: earlier (n, Σ) · deeper | untouched Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| H-HIGH | 1672 · 52 % · +1.16 · +1945.7 | 1672 · 50 % · +1.15 · +1914.7 | -0.02 (-0.09 … +0.05) | -31.0 · -219.8 | +1.179 → +1.168 | -42.3 → -41.7 | -23.3 → -21.6 | 174 · 145, +245.1 · 29, -276.1 · 0, +0.0 | 145, +245.1 · 0, +0.0 | max 0e+00 on 1498 |
| H-RSI | 1672 · 52 % · +1.16 · +1945.7 | 1672 · 47 % · +1.01 · +1695.7 | -0.15 (-0.25 … -0.05) | -250.0 · -534.0 | +1.179 → +1.030 | -42.3 → -40.1 | -23.3 → -18.7 | 275 · 192, +444.1 · 80, -690.5 · 3, -3.5 | 191, +441.3 · 0, +0.0 | max 0e+00 on 1397 |
| H-HIGH-1H | 1672 · 52 % · +1.16 · +1945.7 | 1672 · 51 % · +1.17 · +1956.6 | +0.01 (-0.04 … +0.05) | +10.9 · -109.3 | +1.179 → +1.191 | -42.3 → -42.7 | -23.3 → -22.3 | 94 · 82, +120.2 · 12, -109.3 · 0, +0.0 | 82, +120.2 · 0, +0.0 | max 0e+00 on 1578 |

#### EXH backtest, 5m convention (beside)

| variant | before N · WR · avg · TOTAL % | after N · WR · avg · TOTAL % | Δ / fill (95 % day CI) | Σ Δ · without best 5 % | DCR %/day | max DD % | worst day % | fired · saved (n, Σ) · cut (n, Σ) · other | live-stopped: earlier (n, Σ) · deeper | untouched Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| H-HIGH | 1672 · 52 % · +1.16 · +1944.4 | 1672 · 50 % · +1.14 · +1914.2 | -0.02 (-0.09 … +0.05) | -30.2 · -219.0 | +1.180 → +1.169 | -42.4 → -41.7 | -21.8 → -21.0 | 174 · 145, +245.1 · 29, -275.3 · 0, +0.0 | 145, +245.1 · 0, +0.0 | max 0e+00 on 1498 |
| H-RSI | 1672 · 52 % · +1.16 · +1944.4 | 1672 · 47 % · +1.01 · +1694.8 | -0.15 (-0.25 … -0.05) | -249.6 · -533.7 | +1.180 → +1.031 | -42.4 → -40.3 | -21.8 → -18.6 | 275 · 192, +444.1 · 80, -690.5 · 3, -3.3 | 191, +441.3 · 0, +0.0 | max 0e+00 on 1397 |
| H-HIGH-1H | 1672 · 52 % · +1.16 · +1944.4 | 1672 · 51 % · +1.17 · +1956.1 | +0.01 (-0.04 … +0.05) | +11.7 · -108.5 | +1.180 → +1.192 | -42.4 → -42.7 | -21.8 → -21.0 | 94 · 82, +120.2 · 12, -108.5 · 0, +0.0 | 82, +120.2 · 0, +0.0 | max 0e+00 on 1578 |

#### EXH — per half-year Δ / fill (1m) · N

| variant | 24-H1 | 24-H2 | 25-H1 | 25-H2 | 26-H1 | 26-H2 | better |
|---|---|---|---|---|---|---|---|
| H-HIGH | +0.13 · 17 | -0.24 · 224 | +0.14 · 212 | -0.04 · 476 | +0.10 · 315 | -0.05 · 428 | 3 / 6 |
| H-RSI | -0.24 · 17 | -0.19 · 224 | -0.19 · 212 | -0.08 · 476 | -0.17 · 315 | -0.17 · 428 | 0 / 6 |
| H-HIGH-1H | +0.13 · 17 | -0.17 · 224 | +0.11 · 212 | +0.01 · 476 | +0.03 · 315 | +0.03 · 428 | 5 / 6 |

EXH sensitivity — the 1,672 minus the DL 747 E2 zone (armed 12-12; round cuts run-up ≤ 5 % ∧ high > 1 h): H-HIGH Δ / fill -0.03 on 1633 · H-RSI Δ / fill -0.16 on 1633 · H-HIGH-1H Δ / fill +0.00 on 1633

## C · Supplement — tick confirmation + Route B order flow at the invalidation close (B30 batch fills only, DESCRIPTIVE)

Operator 12-14 "use route B if necessary". Nothing here is tested or decides; no new trigger. Fired (variant × fill) pairs on the batch 1m walk: 24 (7 DIST fills, 10 EXH fills, ALL as traded). Route B (recorder from 11-19) covers ≥ 80 % of the 15 minutes before the close on 17 / 24 pairs (the 11-18 / 11-19 fills predate it).

- **Ticks (DIST, the DL 752 futures aggTrades):** on 12 / 12 DIST fired pairs the last trade before the 15m boundary is above the level on 12 / 12, and no trade reached the stop before that close on 12 / 12 — the 1m walk's invalidation timing is what real time shows. (EXH ticks exist only for the first 5 min after entry (B29 cache) — not read.)

| sleeve · class (covered pairs, all variants pooled; a fill fired by 2 variants counts twice) | n | taker buy share, 15 min before the close (median) | short liquidations $ (median) | ask $ ≤ 0.5 % vs pre-entry (median) |
|---|---|---|---|---|
| DIST · cut winner | 2 | 0.51 | 37,941 | 1.01 |
| DIST · saved loser | 5 | 0.48 | 3,612 | 0.98 |
| EXH · cut winner | 6 | 0.49 | 911 | 0.95 |
| EXH · saved loser | 4 | 0.51 | 4,957 | 1.16 |

Reading: the taker buy share at the invalidation close is ≈ 0.48–0.51 in every cell — aggressive buying does not tell the saved losers from the cut winners. Short liquidations and ask depth differ between cells, but each cell is 2–6 pairs from 1–4 coins (one CYBER fill is both DIST 'cut winner' pairs) — noise at this N, recorded for the fresh-fill read, not a lead.

## Deviations / blind spots (disclosed)

- EXH backtest carries no funding (as `bt_tp_state.w7`, the reference it reproduces 1,672 / 1,672); DIST backtest and the real fills carry funding. An earlier exit on a squeezed coin usually SAVES funding, so the EXH variants are, if anything, priced slightly against themselves.
- RSI warm-up differs from the live 1,500 × 5m read (real fills ≈ 300 × 15m, backtest ≈ 190 × 15m); the stamped signal RSI is reproduced to 0.00 on 66 / 66 real fills and the cross on 1,671 / 1,672 backtest fills.
- 'Live-stopped, deeper' is structurally 0 here: the exit fires at a close below the stop (a close above it means the stop already filled), so live-stopped fills can only exit earlier. The cost of every variant sits in the winners it closes early (the 'cut' column).
- Fresh fills (opened after the PREREG commit): none yet — the 'real fills Δ ≥ 0' leg is read on the in-sample batch only.
- The 15m close inside the fill minute is not checked (walks start the minute after the fill) — no fill opens in a 15m bar's last minute (10–81 s after a close).
- EXH sensitivity with the DL 747 E2 zone removed is shown; the PREREG cohort (1,672) decides.

## Verdict against the PREREG exit pass bar

| sleeve · variant | Δ/fill > 0 & CI > 0 | half-years | Σ Δ w/o best 5 % | DCR | max DD | batch Δ ≥ 0 | verdict |
|---|---|---|---|---|---|---|---|
| DIST R-OPEN | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | FAIL |
| DIST R-MID | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | FAIL |
| DIST R-OPEN-1H | ❌ | ❌ | ❌ | ❌ | ✅ | ✅ | FAIL |
| EXH H-HIGH | ❌ | ❌ | ❌ | ❌ | ✅ | ✅ | FAIL |
| EXH H-RSI | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | FAIL |
| EXH H-HIGH-1H | ❌ | ✅ | ❌ | ✅ | ❌ | ✅ | FAIL |

## What it means

- **No thesis-invalidation exit passes — 0 of 6.** Every variant does what the theory says on the losers (the backtest's live-stopped fills it touches all exit earlier: DIST R-MID saves 273 stops +610 pts, EXH H-RSI 191 stops +441 pts) but closes more than that in winners that were still going to TP (R-MID cuts 82 winners −858, H-RSI 80 winners −691). A 15m close back above the signal level is not a reliable 'the sellers lost' signal: a large share of DIST / EXH winners make exactly that round trip first and then fall to TP.
- **The best rows are ≈ 0, not an edge:** EXH H-HIGH-1H +0.01 / fill (CI −0.04 … +0.05, 5 / 6 half-years, but negative without the best 5 %, max DD a hair worse, fires on 0 batch fills); DIST R-OPEN −0.06 (CI crosses 0, 2 / 7). R-MID and H-RSI are worse with the whole CI below 0.
- **The batch agrees (in-sample):** the rule that fires most (H-RSI) costs EXH −0.56 / fill on the 53 kept (DCR +1.12 → +0.46 %/day); DIST R-MID saves 5 stops (+8.3) but cuts one +10 winner (−11.5). Most stopped losers never closed a 15m bar back above the signal level before the stop (kept stops touched by any variant: DIST 5 of 13, EXH 3 of 23) — the stop came inside one 15m bar, which a close-based exit cannot catch.
- **Keep Exit B (DIST) and today's EXH exit; no change.** 1m and the 5m convention give the same Δ to ±0.01 (the exits key on 15m closes). Re-open trigger: a fresh-fill read of the same frozen variants at the next batch review is NOT warranted (backtest fails); re-open only with a new pre-registered exit idea.

