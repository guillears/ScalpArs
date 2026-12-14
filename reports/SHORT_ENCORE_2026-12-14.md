# SHORT_ENCORE — re-short after a DIST / EXH take profit when the fall keeps going (2026-12-14)
Pre-registered in `reports/SHORT_ENCORE_2026-12-14_PREREG.md` (written before any outcome). Script `scripts/SHORT_ENCORE_2026-12-14.py`, data `reports/SHORT_ENCORE_2026-12-14_data/` (per-trade CSVs there). Research only, no bot / config change.
**Verdict: FAIL — NO CHANGE.** DIST-ENCORE main: 320 trades · -1.58 %/trade · legs ✗✗✗✗✗✓ · EXH-ENCORE main: 581 trades · -0.16 %/trade · legs ✗✗✗✗✗✓
## Question and theory
After a DIST / EXH short banks its TP, the coin sometimes keeps collapsing (MIRA 12-14: DIST +9.96 % in 70 s, then ≈ −27 %). Holding the winner past the TP was refuted several times. ENCORE_LONG's mirror: keep the TP, and open a SEPARATE short only once the fall has confirmed (a 5m close ≥ TP + 4 % below the original entry within 24 h), managed like ENCORE (+10 % net stop, 5 × ATR(1h) trail, 5 days). Theory: a coin still falling well past the TP is in a true breakdown (distribution done, longs capitulating) and the move after the confirmation is fat-tailed; TP-then-bounce trades never trigger.
## Prior-study check
| Study | What | Verdict |
|---|---|---|
| DL 645 | DIST early ATR trail | 0 / 7 half-years |
| DL 752 | DIST trail arm 4 / 2 % (ticks) | −0.59 |
| DL 636 | TP runner HT / EXH / DIST | no TP-time signal; DIST ≈ 0 HOLDOUT |
| DL 647 | EXH runner + floor | refuted |
| DL 731 | higher TP caps | 1 / 90 = luck |
| DL 637 | Route B hold signal | none |
| DL 655 | re-short after a LOSING EXH ≤ 24 h | no edge |
| scout_tp_runner_636 (forward) | EXH Σ −12.7 (20 hits), HT Σ −14.3 | negative |

NEW here: a separate trade after the TP is banked AND the fall has confirmed (DL 677 design mirrored); the winner is never touched. Never tested on shorts.
## Method
- **Setups**: the kept backtest fills whose today's-exit walk closed at TP — DIST 526 of 1,493 (TP 10 %), EXH 837 of 1,672 (TP 7 %); each setup's own entry price and TP. Touch minute = the walk's exit minute (bt_dist / bt_exh `x0` − 1 min).
- **Paths**: futures 5m from the backtests' own source chain (`frenzy_ta_build.load` + the B29 parity tails) for the trigger, 24 h volume and the 1h bars (1h OHLC aggregated from 12 × 5m = the 1h kline; an hour with a missing 5m bar is left out and its ATR fails closed); futures 1m for entry / stop / trail (local caches when they hold every minute of the 120 h, else fapi, page-cached in the data folder).
- **Rule** exactly as pre-registered (see the script docstring); one try per setup; one SHORT_ENCORE position per coin per sleeve (a second trigger on a coin already held is skipped). Funding: cached settlements + fapi `fundingRate` for uncovered months; a month nobody holds → −0.05 % per 8 h.
- **Stats**: day-block bootstrap (blocks = encore entry days, 4,000 resamples, seed 14), two-sided 98.75 % (Bonferroni over 4 variants). DESIGN / HOLDOUT and half-years by the setup's entry. DCR at one size X = 0.5 × 0.24375 × 5 = 0.609 on the parent's backtest calendar span (entry day booking, as TP4_EXH_DIST); max DD on the daily-compounded path.
## Validation
- DIST setups: bt_dist net = dist_backtest net on 1481 / 1493; exit kind = DIST_EXIT_PARITY V0_1m on 1493 / 1493; TP touch minute = V0_1m exit minute on 526 / 526 TP setups.
- EXH setups: bt_exh net = B29 walker w7 on 1672 / 1672; TP-vs-not agrees on 1672 / 1672.
- Unit check — trigger: the touch candle is skipped, the first close ≤ level counts, the 24 h edge is inclusive of the candle whose last bar is < 24 h ✓
- Unit check — walk: stop = +10 % net exactly at its level (net −10.00 before the exit slip), the trail uses the lowest price before the bar, gaps exit at the open, 120 h cap ✓
- Unit check — ATR(1h): mean true range of the 14 hours closed at the bar's hour start, NaN with < 15 hours (fails closed → stop only) ✓
- Trigger re-check: 12 random main triggers (seed 14) recomputed from fresh fapi 5m klines → 12 / 12 identical decision minutes (scratch check, run 12-14 — FROZEN text, not recomputed by a re-run).
- 5m TP-touch check (FROZEN at the 12-14 run): the touch minute's 5m candle reaches the TP level on 1,363 / 1,363 setups; no earlier 5m candle after the entry candle reaches it on 1,349 / 1,363 (the 14 others: the TP and an earlier same-candle wick / stop-first ordering inside 5m — the 1m walk decides).
- 1m paths: 822 from local caches, 1227 from fapi or its page cache (91 live requests). Funding: 0 trade-reads fell back to the missing-month charge.

## Results — backtest (decides)
| Sleeve | Variant | setups | N trig | days | WR | avg % | total % | w/o best 3 (avg · Σ) | best-3 share | lose streak | hold med h | funding Σ / avg | stop / trail / time | 98.75 % CI | DESIGN N · avg | HOLDOUT N · avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DIST | main | 526 | 320 | 246 | 37 % | -1.58 | -504.1 | -2.07 · -655.5 | — % | 14 | 24.7 | -77.2 / -0.24 | 136 / 171 / 13 | [-3.15, +0.17] | 74 · +1.13 | 246 · -2.39 |
| EXH | main | 837 | 581 | 361 | 39 % | -0.16 | -91.4 | -0.44 · -251.8 | — % | 20 | 31.4 | -417.1 / -0.72 | 200 / 345 / 36 | [-1.41, +1.04] | 124 · -1.78 | 457 · +0.28 |
| DIST | trail3 | 526 | 320 | 246 | 37 % | -1.27 | -405.3 | -1.75 · -555.4 | — % | 10 | 14.8 | -63.3 / -0.20 | 105 / 215 / 0 | [-2.74, +0.29] | 74 · +0.49 | 246 · -1.80 |
| EXH | trail3 | 837 | 581 | 361 | 42 % | -0.09 | -50.6 | -0.31 · -179.3 | — % | 10 | 18.1 | -334.4 / -0.58 | 147 / 434 / 0 | [-1.12, +0.98] | 124 · -1.38 | 457 · +0.26 |
| DIST | trig2 | 526 | 395 | 300 | 39 % | -0.68 | -267.1 | -1.07 · -420.6 | — % | 12 | 27.4 | -105.1 / -0.27 | 154 / 216 / 25 | [-2.20, +0.96] | 109 · +1.33 | 286 · -1.44 |
| EXH | trig2 | 837 | 706 | 411 | 42 % | +0.28 | +196.1 | +0.03 · +21.2 | 89 % | 14 | 32.0 | -502.1 / -0.71 | 242 / 418 / 46 | [-0.92, +1.48] | 166 · -1.51 | 540 · +0.83 |
| DIST | vol130 | 526 | 138 | 128 | 36 % | -0.39 | -54.3 | -1.52 · -205.7 | — % | 7 | 24.4 | -62.3 / -0.45 | 62 / 65 / 11 | [-3.31, +2.87] | 47 · +1.83 | 91 · -1.54 |
| EXH | vol130 | 837 | 342 | 248 | 36 % | -0.50 | -170.0 | -0.97 · -330.3 | — % | 15 | 27.9 | -320.0 / -0.94 | 141 / 177 / 24 | [-2.20, +1.34] | 94 · -2.37 | 248 · +0.21 |

### Half-years (N · avg % · Σ %)

| DIST | 2023-H2 | 2024-H1 | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 | positive |
|---|---|---|---|---|---|---|---|---|
| main | 14 · -3.12 · -43.6 | 11 · -2.37 · -26.1 | 14 · +2.32 · +32.5 | 35 · +3.45 · +120.7 | 104 · -2.58 · -268.4 | 69 · -2.26 · -156.0 | 73 · -2.24 · -163.2 | 2 / 7 |
| trail3 | 14 · -3.01 · -42.1 | 11 · -0.51 · -5.6 | 14 · -0.97 · -13.5 | 35 · +2.79 · +97.5 | 104 · -1.48 · -154.0 | 69 · -2.01 · -138.4 | 73 · -2.04 · -149.2 | 1 / 7 |
| trig2 | 19 · -1.45 · -27.5 | 17 · -1.95 · -33.2 | 29 · +1.01 · +29.2 | 44 · +4.00 · +176.2 | 120 · -1.30 · -155.7 | 83 · -1.33 · -110.4 | 83 · -1.76 · -145.7 | 2 / 7 |
| vol130 | 10 · -2.43 · -24.3 | 8 · -2.10 · -16.8 | 10 · +3.38 · +33.8 | 19 · +4.92 · +93.4 | 43 · -1.94 · -83.3 | 28 · -1.20 · -33.6 | 20 · -1.18 · -23.6 | 2 / 7 |

| EXH | 2024-H1 | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 | positive |
|---|---|---|---|---|---|---|---|
| main | 4 · +3.61 · +14.4 | 61 · -2.45 · -149.5 | 59 · -1.45 · -85.5 | 158 · +0.55 · +87.7 | 127 · +1.60 · +202.8 | 172 · -0.94 · -161.3 | 3 / 6 |
| trail3 | 4 · +2.54 · +10.2 | 61 · -1.73 · -105.5 | 59 · -1.28 · -75.5 | 158 · -0.23 · -36.5 | 127 · +1.30 · +165.6 | 172 · -0.05 · -8.9 | 2 / 6 |
| trig2 | 6 · +0.18 · +1.1 | 85 · -2.12 · -179.9 | 75 · -0.97 · -72.5 | 197 · +1.49 · +294.5 | 141 · +2.08 · +293.3 | 202 · -0.69 · -140.3 | 3 / 6 |
| vol130 | 3 · +6.18 · +18.6 | 49 · -3.64 · -178.3 | 42 · -1.50 · -63.1 | 93 · +2.21 · +205.9 | 65 · +0.35 · +22.6 | 90 · -1.95 · -175.6 | 3 / 6 |

### Parent + encore, one size (X = 0.609)
| Sleeve | Variant | DCR parent → + encore (%/day) | max DD parent → + encore |
|---|---|---|---|
| DIST | main | +0.624 → +0.323 | -53.0 → -77.9 |
| EXH | main | +1.186 → +0.957 | -41.3 → -58.9 |
| DIST | trail3 | +0.624 → +0.383 | -53.0 → -70.1 |
| EXH | trail3 | +1.186 → +1.029 | -41.3 → -59.3 |
| DIST | trig2 | +0.624 → +0.411 | -53.0 → -78.0 |
| EXH | trig2 | +1.186 → +1.082 | -41.3 → -71.2 |
| DIST | vol130 | +0.624 → +0.564 | -53.0 → -62.0 |
| EXH | vol130 | +1.186 → +0.965 | -41.3 → -52.5 |

### Pass legs (main decides; others shown)
| Sleeve | Variant | ① avg > 0, CI > 0 | ② DESIGN & HOLDOUT > 0 | ③ half-years ≥ 4 | ④ w/o best 3 > 0 | ⑤ DCR up, DD ≤ 2 pts worse | ⑥ ≥ 30 on ≥ 15 days | PASS |
|---|---|---|---|---|---|---|---|---|
| DIST | main | ✗ | ✗ | ✗ (2 / 7) | ✗ | ✗ | ✓ | **fail** |
| EXH | main | ✗ | ✗ | ✗ (3 / 6) | ✗ | ✗ | ✓ | **fail** |
| DIST | trail3 | ✗ | ✗ | ✗ (1 / 7) | ✗ | ✗ | ✓ | **fail** |
| EXH | trail3 | ✗ | ✗ | ✗ (2 / 6) | ✗ | ✗ | ✓ | **fail** |
| DIST | trig2 | ✗ | ✗ | ✗ (2 / 7) | ✗ | ✗ | ✓ | **fail** |
| EXH | trig2 | ✗ | ✗ | ✗ (3 / 6) | ✓ | ✗ | ✓ | **fail** |
| DIST | vol130 | ✗ | ✗ | ✗ (2 / 7) | ✗ | ✗ | ✓ | **fail** |
| EXH | vol130 | ✗ | ✗ | ✗ (3 / 6) | ✗ | ✗ | ✓ | **fail** |

### Overlap (main)
- Skipped by one-position-per-coin: {('DIST', 'main'): 5, ('DIST', 'trail3'): 5, ('DIST', 'trig2'): 8, ('DIST', 'vol130'): 2, ('EXH', 'main'): 7, ('EXH', 'trail3'): 7, ('EXH', 'trig2'): 7, ('EXH', 'vol130'): 5}.
- DIST-ENCORE 320 trades: a DIST parent fill on the same coin open during the encore 19 · the other sleeve's parent on the same coin 6 · max concurrent encore positions 5.
- EXH-ENCORE 581 trades: a EXH parent fill on the same coin open during the encore 0 · the other sleeve's parent on the same coin 1 · max concurrent encore positions 8.
- DIST-ENCORE trades overlapping an EXH-ENCORE trade on the same coin: 56.

### Trigger funnel
| Sleeve | TP setups | +4 trigger (24 h) | of which vol ≥ $20M | ≥ $130M | +2 trigger | vol ≥ $20M |
|---|---|---|---|---|---|---|
| DIST | 526 | 340 | 333 | 143 | 421 | 413 |
| EXH | 837 | 595 | 589 | 348 | 716 | 714 |

Setups whose 5m path ends inside the 24 h window (no trigger found): {}.

## Real fills (B30, 11-18 → 12-14; in-sample — the study's motivation; shown, never deciding)
37 DIST / EXH fills closed at TP on today's stack (+ later fills as booked). Per sleeve and variant (trades · Σ net %):

| Sleeve | TP setups | main | trail3 | trig2 | vol130 |
|---|---|---|---|---|---|
| DIST | 9 | 7 · +66.1 | 7 · +36.0 | 7 · +70.4 | 2 · -15.6 |
| EXH | 28 | 21 · -14.3 | 21 · -69.8 | 25 · -18.5 | 7 · -6.1 |

Main variant outcome by sleeve (OPEN = still running at the export, marked to the last closed 1m bar):

| Sleeve | TP setups | triggered | STOP | TRAIL | TIME | OPEN | waiting / no trigger / vol | closed Σ net % (WR) | open marks Σ % |
|---|---|---|---|---|---|---|---|---|---|
| DIST | 9 | 7 | 2 | 2 | 1 | 2 | 2 | +57.2 (60 %, N 5) | +8.9 (N 2) |
| EXH | 28 | 21 | 9 | 10 | 0 | 2 | 7 | -33.0 (32 %, N 19) | +18.7 (N 2) |

The motivating MIRA DIST fill (TP touch 2026-12-14 16:01 UTC): main → OPEN -3.57 % (1.8 h, trig 12-14 16:10).

## Deviations from the pre-registration
- None in the rule, variants, constants or pass legs. Implementation choices (stated, not deviations): the 1h ATR bars are aggregated from the 5m source (12 × 5m = the 1h kline; an hour with a missing 5m bar fails closed); half-years and DESIGN / HOLDOUT are cut on the SETUP's entry time; one position per coin is applied per sleeve (cross-sleeve overlap reported); the full cohort was walked (no sample needed: 2,049 trigger walks, 1m from local caches or fapi within the weight budget); funding real for every trade (no missing-month charge).

## Meaning
- **Both sleeves fail every money leg on the main variant** (legs ①–⑤ ✗, only ⑥ count ✓). DIST-ENCORE 320 trades · 37 % · −1.58 %/trade, −2.07 without the best 3; EXH-ENCORE 581 · 39 % · −0.16 (−0.44). No variant passes: the best cell (EXH +2 trigger, +0.28 / trade) has a CI across 0, DESIGN −1.51 vs HOLDOUT +0.83, 3 / 6 half-years, and lowers the parent's DCR.
- **The theory is wrong on the data:** a fall past TP + 4 % is NOT rare (DIST 64.6 % · EXH 71.1 % of TP setups confirm within 24 h), so the trigger does not isolate MIRA-type breakdowns — it fires on most spike-fades, which then bounce into the +10 % stop (DIST 136 / 320 and EXH 200 / 581 exits are stops, −10.3 each) more often than they trend. The giants exist (best trades +42 … +72 %; trail exits avg +3.6, 5-day holds +21) but they do not pay for the stops; no half-year pattern is stable (DIST positive only 2024-H2 / 2025-H1, EXH flips sign half-year to half-year).
- **Adding it hurts the book:** one-size DCR DIST +0.624 → +0.323 %/day (max DD −53 → −78), EXH +1.186 → +0.957 (−41 → −59). Funding costs the short ≈ −0.2 to −0.9 % per trade (crashed coins carry negative funding).
- **Real B30 fills look good on DIST (in-sample, 7 triggers)** — the study's motivation (ROBO / STABLE / TNSR-type collapses); the same window on EXH is negative, and the backtest reads DIST 2026-H2 at −2.24 / trade on 73 triggers. A handful of recent winners is the selection that prompted the question, not evidence.
- **Verdict: NO CHANGE, no observe line** (the OBSERVE-FIRST rule needs a pass first). Re-open only with a NEW discriminator that separates the trending confirmations from the bouncing ones at trigger time, pre-registered and tested on this same machinery (the per-trade data is in the data folder); holding / trailing the parent stays refuted (DL 636 / 645 / 647 / 731 / 752).
