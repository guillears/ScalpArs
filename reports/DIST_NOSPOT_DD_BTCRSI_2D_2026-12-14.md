# DIST and NOSPOT × (deep BTC drawdown ∧ BTC bouncing intraday): Addendum 1 of the EXH 2D test (2026-12-14, research only, no bot change)

Pre-registration: reports/EXH_DD_BTCRSI_2D_2026-12-14_PREREG.md, "Addendum 1" (written after the EXH result and before either sleeve was computed).
Script: scripts/DIST_NOSPOT_DD_BTCRSI_2D_2026-12-14.py (a copy of the EXH template, adapted per sleeve). Log and BTC caches: reports/DIST_NOSPOT_DD_BTCRSI_2026-12-14_data/.
The zone, the two sensitivities and the six pass legs are the frozen EXH ones. No other cut was tried.

## Plain answer
| sleeve | backtest zone (N · WR · avg %/fill) | rest | breakeven WR | 95 % day-block CI of the zone mean | blocking: DCR %/day · max DD | legs passed | verdict |
|---|---|---|---|---|---|---|---|
| EXH (DL 760, for comparison) | 23 · 30 % · −1.32 | 1,649 · 52 % · +1.20 | 41.9 % | −3.54 … +1.60 | +1.154 → +1.178 · −41.3 → −41.3 | 5 / 6 (② fails) | OBSERVE / HALF-SIZE candidate (armed by the operator as a declared override, DL 760) |
| **DIST** | **10 · 60 % · +3.23** | 1,483 · 43 % · +0.98 | 35.5 % | −1.18 … +7.53 | +0.624 → +0.609 (worse) · −53.0 → −53.0 | 1 / 6 | **TOO FEW TO JUDGE, and pointing the wrong way.** The zone wins. |
| **NOSPOT** | **14 · 43 % · −0.31** | 529 · 53 % · +0.94 | 45.2 % | −3.35 … +3.04 | +0.244 → +0.247 · −31.9 → −31.9 | 3 / 6 (①③⑥) | **TOO FEW TO JUDGE** (one fill short of N 15). Weakly the same sign as EXH. |

1. **The EXH effect does not carry over to DIST.** On DIST's backtest the zone is the sleeve's best pocket (+3.23 %/fill against +0.98). Blocking it
   lowers the daily compound return. Part of the reason is that DIST already has a crash filter (DL 651: drawdown ≤ −20 % ∧ coin funding ≥ +0.005 %).
   That filter has already removed the zone fills that lose (see "DIST" below). The RSI ≥ 55 sensitivity (19 fills, +1.98) is also positive.
2. **NOSPOT leans the same way as EXH but is too thin to judge.** There are 14 zone fills (the bar is 15), at −0.31 %/fill against +0.94 for the rest.
   The CI is wide (−3.35 … +3.04) and the half-years disagree. The RSI ≥ 55 sensitivity is clearer: 24 fills · 38 % · −1.04, blocking raises the DCR
   +0.244 → +0.259, and it passes ①③④⑥. It still fails ② (CI) and ⑤ (half-years). The PREREG does not let a sensitivity decide.
3. **Batch (B30):** DIST zone 3 fills · −0.19 (blocking raises the DCR +0.333 → +0.356 but worsens max DD). NOSPOT zone 2 fills, both losers · −4.86
   (one of them today: FIGHT 12-14 15:30). Both batches are far too small to mean anything, and the backtest decides.
4. **No change proposed.** The theory predicted "the zone loses on both". DIST contradicts it (it may already be absorbed by DL 651). NOSPOT has no verdict.
   The operator decides whether to watch NOSPOT; see "Verdicts" below.

## Data (reconciled)
| input | file | N |
|---|---|---|
| B30 batch, today's stack | reports/B30_TODAY_STACK_2026-12-14_data/today_stack.csv (`s`, `blk` empty = kept, `net`) | DIST 26 rows → **22 kept** (4 TODAY_FILTERS_B29) · NOSPOT **3 kept** |
| batch stamps | the export scalpars_orders_paper_2026-12-14_17-43-27.csv: `entry_btc_rsi_closed`, `entry_btc_off30d_high_pct` (shown beside) | DIST 26 / 26 stamped · NOSPOT 3 / 3 |
| DIST backtest | reports/THEORY6_ADD1_2026-12-14_data/bt_dist.csv.gz, `net0` = today's Exit B (TP min(20×ATR, 10 %) · SL min(1.5×ATR, 6 %) · 24 h) | **1,493** kept on today's stack (RSI1h ≥ 74.07 minus the 43 DL 651 crash-funding blocks; = the DL 752 / B29 set), 2023-07-01 → 2026-11-17 |
| NOSPOT backtest | reports/NOSPOT_SLEEVE2_2026-12-11_data/bt_trades.pkl, `net` = today's EXH exit (TP min(20×ATR, 7 %) · SL min(1.5×ATR, 6 %) · 24 h), filtered to today's NOSPOT rule vd ≥ 0.9685 ∧ glA_chg1h ≥ 0 (values read from trading_config.json → thresholds) | 2,699 no-spot signals → **543** (= the DL 727 cell; HOLDOUT 483 · +0.90 reproduced), 2023-11-29 → 2026-11-16 |
| BTC 5m RSI(14) | fapi BTCUSDT 5m: own fetch 2023-06-01 → 2024-05-01 + the B28 cache (btc_5m_2024.pkl) to 2026-12-09, the engine's RSI (entry_feature_factory), last bar closed at or before the entry | 370,829 bars, 0 gaps · **parity vs exh_btc_rsi5.csv: 2,302 / 2,302 identical (max abs Δ 0.0000)** |
| BTC drawdown | fapi BTCUSDT 1d (limit 1500, cached): close ÷ max(30 daily highs) − 1, shifted one day (the last closed daily close) | 100 % coverage on every backtest fill |

One-size X = invest × 0.24375 × lev = 0.5 × 0.24375 × 5 = **0.609** for both (distribution_ / nospot_ invest 0.5 · lev_mult 0.25 under "thresholds").
Breakeven WR = |avg loss| ÷ (avg win + |avg loss|) on each sleeve's own kept backtest fills.
DCR = one-size daily compound over every calendar day of the span. Backtest fills are booked on their entry day (the EXH template / DL 726 convention; holds ≤ 24 h).
That is why DIST's base DCR reads +0.624, not the +0.609 quoted elsewhere (those reads book by exit day).

## DIST (DISTRIBUTION_SHORT)

### ① Batch B30 (11-18 → 12-14, today's stack, 22 kept)
Every DIST fill was inside the drawdown (previous close −43.8 … −25.3 %; the live stamp −44.3 … −24.8 % puts the same fills in the zone). 3 had BTC RSI ≥ 60.

| set | zone N · WR · avg · Σ · days | rest | total % before → after | DCR %/day | max DD % | worst day % |
|---|---|---|---|---|---|---|
| main (previous-close drawdown ≤ −20 % ∧ RSI ≥ 60) | 3 · 33 % · −0.19 · Σ −0.6 · 3 d | 19 · 42 % · +1.01 · Σ +19.1 | +18.5 → +19.1 | +0.333 → +0.356 | −17.1 → −18.8 | −7.4 → −7.4 |
| live-stamp drawdown (beside) | identical | | | | | |
| sensitivity ≤ −25 % | identical (every fill ≤ −25 %) | | | | | |
| sensitivity RSI ≥ 55 | 7 · 43 % · +1.01 · Σ +7.1 · 7 d | 15 · 40 % · +0.76 | +18.5 → +11.5 | +0.333 → +0.213 | −17.1 → −12.3 | −7.4 → −6.5 |

Today (12-14): 1 DIST fill, not in the zone.

### ② Backtest (decides): 1,493 fills, breakeven WR 35.5 % (avg win +8.76 / avg loss −4.83)
| cut | zone N · WR · avg · Σ · days | rest | 95 % day CI | episodes | largest day / pair share of zone loss | DCR before → after | max DD | legs ①②③④⑤⑥ |
|---|---|---|---|---|---|---|---|---|
| **MAIN ≤ −20 % ∧ RSI ≥ 60** | 10 · 60 % · +3.23 · Σ +32.3 · 10 d | 1,483 · 43 % · +0.98 | −1.18 … +7.53 | 8 | 30 % / 30 % | +0.624 → +0.609 | −53.0 → −53.0 | ✗ ✗ ✓ ✗ ✗ ✗ |
| ≤ −25 % ∧ RSI ≥ 60 | 3 · 67 % · +4.15 | 1,490 · 43 % · +0.99 | −6.30 … +9.83 | 3 | 100 % / 100 % | +0.624 → +0.618 | same | ✗ ✗ ✗ ✗ ✗ ✗ |
| ≤ −20 % ∧ RSI ≥ 55 | 19 · 53 % · +1.98 · 16 d | 1,474 · 43 % · +0.99 | −1.17 … +5.43 | 10 | 21 % / 13 % | +0.624 → +0.606 | same | ✗ ✗ ✓ ✓ ✗ ✗ |

- Half-years (main zone): 2024-H2 1 · −5.88 · 2025-H2 4 · −1.35 · 2026-H1 4 · +8.44 · 2026-H2 1 · +9.83. None holds ≥ 5 fills, so ⑤ cannot pass.
- Inside the drawdown: RSI ≥ 60 10 · +3.23 vs RSI < 60 35 · +0.29. Outside the drawdown, RSI ≥ 60 280 · +1.31. The sign is the opposite of EXH's.
- **Context: the DL 651 overlap.** This is a cohort-completeness read, not part of the test. DL 651 already blocks 43 crash-zone DIST signals (funding ≥ +0.005 %), and all 43 have drawdown ≤ −20 %.
  10 of those 43 also have RSI ≥ 60, at 30 % WR · −1.58 (Exit B, net_LIVE from reports/DIST_WL_2026-11-18_trades.csv.gz). Without DL 651, the zone would be
  20 · 45 % · ≈ +0.83. Its losers sit on the high-funding side, which DL 651 already removes. What is left on today's stack (funding < +0.005 %) wins.
  The EXH squeeze shape exists in DIST's raw signals, and DL 651 already handles it.

**Verdict DIST: TOO FEW TO JUDGE (10 < 15 zone fills).** On every read the zone is positive and blocking it lowers the DCR, so it is not even an observe
candidate. It fails ①, ②, ⑤ and ⑥ on top of ④.

## NOSPOT (NOSPOT_SHORT)

### ① Batch B30 (sleeve live from 12-11; 3 kept fills, 12-13 → 12-14)
All 3 fills were in the drawdown (previous close −33.4 … −30.5 %; live stamp −31.1 … −28.8 %). 2 had BTC RSI ≥ 60.

| set | zone N · WR · avg · Σ · days | rest | total % before → after | DCR %/day (12-11 → 12-14) | max DD % | worst day % |
|---|---|---|---|---|---|---|
| main | 2 · 0 % · −4.86 · Σ −9.7 · 2 d | 1 · 100 % · +6.97 | −2.8 → +7.0 | −0.442 → +1.045 | −3.8 → 0.0 | −3.8 → 0.0 |
| live-stamp drawdown · ≤ −25 % · RSI ≥ 55 | identical | | | | | |

Today (12-14): 1 NOSPOT fill, in the zone (−3.54); blocking would have left the day at 0. Three fills prove nothing either way.

### ② Backtest (decides): 543 fills, breakeven WR 45.2 % (avg win +6.67 / avg loss −5.49)
| cut | zone N · WR · avg · Σ · days | rest | 95 % day CI | episodes | largest day / pair share of zone loss | DCR before → after | max DD | legs ①②③④⑤⑥ |
|---|---|---|---|---|---|---|---|---|
| **MAIN ≤ −20 % ∧ RSI ≥ 60** | 14 · 43 % · −0.31 · Σ −4.4 · 12 d | 529 · 53 % · +0.94 | −3.35 … +3.04 | 11 | 29 % / 15 % | +0.244 → +0.247 | −31.9 → −31.9 | ✓ ✗ ✓ ✗ ✗ ✓ |
| ≤ −25 % ∧ RSI ≥ 60 | 6 · 50 % · +0.29 | 537 · 53 % · +0.92 | −4.14 … +4.63 | 5 | 34 % / 34 % | +0.244 → +0.243 | same | ✗ ✗ ✗ ✗ ✗ ✗ |
| ≤ −20 % ∧ RSI ≥ 55 | 24 · 38 % · −1.04 · Σ −25.0 · 18 d | 519 · 53 % · +1.00 | −3.44 … +1.16 | 11 | 15 % / 8 % | +0.244 → +0.259 | same | ✓ ✗ ✓ ✓ ✗ ✓ |

- Half-years (main zone): 2024-H2 1 · −3.46 · 2025-H2 5 · −1.14 · 2026-H1 8 · +0.60. Only 1 of the 2 half-years with ≥ 5 fills is negative, so ⑤ fails.
  The RSI ≥ 55 cut shows the same split: 2025-H2 9 · −3.34 against 2026-H1 14 · +0.61.
- Inside the drawdown: RSI ≥ 60 14 · −0.31 vs RSI < 60 38 · +0.22. Outside the drawdown, RSI ≥ 60 96 · +0.34. This is the same direction as EXH, but much weaker.
- Concentration is fine (no day or pair carries ≥ 50 % of the zone loss), and max DD does not change.

**Verdict NOSPOT: TOO FEW TO JUDGE (14 < 15 zone fills).** It is one fill short. Of the legs that can be read, ① (43 % < 45.2 %), ③ and ⑥ pass, and ② and ⑤ fail.
If N had been 15 it would read "OBSERVE / HALF-SIZE candidate", the same grade as EXH. The RSI ≥ 55 sensitivity reaches that grade, but a sensitivity is
"reported, not decisive" in the PREREG. A NOSPOT observe line would therefore be the operator's call, and is not a result of this test. There is no
ship or arm case.

## Doubts and caveats
- **DIST and NOSPOT backtests are not the same span as EXH's.** EXH's RSI file starts 2024-06, DIST's backtest starts 2023-07 and NOSPOT's 2023-11. Every zone fill
  in all three falls in 2024-H2 or later, so this does not bias the zone. The longer spans only add rest-of-sleeve days to the DCR.
- **The NOSPOT backtest is the DL 727 cell as studied.** It has no one-position-per-coin replay beyond what bt_trades.pkl already has, and no depth guard. NOSPOT's
  live rules carry none of SSC_OIVOL / BEAR80 / EARLY_SPIKE / CROWDED_SHORTS, so none were applied.
- **DIST `net0` vs the older `net_LIVE`:** they differ on 12 of 1,493 fills (THEORY6's re-walk). net0 was used for the test, and net_LIVE only for the 43 DL 651-blocked
  fills (context).
- **Every batch fill of both sleeves is inside the drawdown**, so the batch read is effectively "RSI ≥ 60 or not" in the current crash. It is very small (DIST 3, NOSPOT 2 zone fills).
- The zone was frozen on EXH and is applied blind here, so there is no in-sample haircut to apply. But NOSPOT's sleeve rule itself was picked on 12 real setups (DL 727).
