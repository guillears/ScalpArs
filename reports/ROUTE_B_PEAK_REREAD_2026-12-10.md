# ROUTE_B_PEAK — pre-registered re-read, 2026-12-10 (plan item ②u2 · DECISION_LOG 626)

**Question (operator, 11-21/22):** a trade gets close to its TP and turns back (an HT long peaks at +5.98 vs TP +6; an EXH short peaks at +6.16 vs TP 7). Should a Route B order-flow variable trigger a sell below the TP?
**Frozen re-read:**
- ① EXH + CAPITULATION_LIQ add-on exit (≥ $5k long liquidations on the coin over the last 3 min, armed at ≥ +3.5 %) must beat BOTH today's exit (TP 7, re-priced) AND the plain ½-TP exit on avg %/fill. REAL fills only. Otherwise the line is retired.
- ② WILLY_HT: does CAPITULATION_LIQ let the fills that go on to TP +6 run, or does it cut them like a plain TP +3?

Research only: no bot, config or strategy change. **All numbers UNVERIFIED** (gaps listed under blind spots).

## Verdict
- **① EXH + CAPITULATION_LIQ: RETIRED.**
  - On 43 kept REAL fills: today +1.41 %/fill, CAPITULATION_LIQ +0.85, ½-TP +0.64.
  - It beats ½-TP but loses to today by −0.56 (90 % CI −1.10 … +0.17). It fails the "beat both" rule.
  - The NEW out-of-sample fills give the same answer: 38 fills, today +1.08 vs CAPITULATION_LIQ +0.57 vs ½-TP +0.43.
  - It cut 18 of the 23 TP-7 winners and saved 2 stops.
- **② WILLY_HT: it cuts winners like a plain TP +3.**
  - Every kept HT fill that reached +3.03 % inside its booked life went on to TP 6 (7 of 7; 9 TP-6 winners in all — 2 in-sample TP-5-era fills reach TP 6 only in the re-walk and never arm).
  - CAPITULATION_LIQ fired on 6 of the 7 armed winners (cut 6 of 7) and let only 1 run. It fired the same minute as ½-TP or within a few minutes.
  - Result: +2.09 vs today +3.44 %/fill (Δ −1.34, CI −1.91 … −0.87). The CI excludes 0 at 6 days.
  - NEW only: 7 fills, Δ −1.46, 4 of 5 TP winners cut.
- **Secondary reads (BOOK_FLIP / LH2 / others):** no rule beats today on EXH or HT, on all fills or on NEW. The 11-22 SHADOW hint (EXH CAPITULATION_LIQ +0.20, BOOK_FLIP +0.34 on 2–3 days) did not hold on 21 days of SHADOW: −0.05 (95 % CI −0.15 … +0.04) and +0.02.
- **Bottom line:** no exit change and no new observe line. The order-flow exit line from DL 626 is closed.

## Data
- **Route B:** per-minute summaries from 2026-11-19 23:00 to 2026-12-10 20:00 UTC (502 hours, about 20.9 days).
  - The 12-10 12:00–20:00 hours were pulled read-only from S3 into the cache before the build.
  - Liquidation coverage: the stream was readable on every armed decision minute. It is a ≤ 1/s/coin sample, so the numbers are a lower bound.
  - Look-ahead check: 77,011 (trade, minute, variable) values, **0 mismatches**.
- **Orders:** `load_orders` picked the newest export, `scalpars_orders_paper_2026-12-10_16-19-34.csv`, after deduplicating it against the older exports.
  - REAL = closed bot fills opened at or after 2026-11-19 23:23:30 UTC: 122 fills, 0 probes, 0 open.
  - ENCORE (4) is not in the study's sleeves.
  - Binance budget: the limiter capped weight at ≤ 1,000/min and read the used-weight header. There was no 418 or 429.
- **Kept-fill filter (operator requirement):**
  - Base: the B28 review's today's-stack file (`reports/BATCH28_REVIEW_2026-12-09_data/today_stack.csv`, rows where `blk` is empty).
  - Then DL 693 MARKET_CRASH and DL 694 EXH_CROWDED_SHORTS, applied exactly as `scripts/BATCH28_PORTFOLIO_2026-12-09.py` applies them.
  - Matching is on (opened_at to the second, pair, direction).
  - **0 fills could not be matched.**
  - 3 fills were opened after that file's last fill (12-09 11:55 UTC): FB 12-09 20:00, HT 12-10 08:55 and DIST 12-10 16:00. All three opened after the DL 693/694 deploys (commits at 13:43 / 14:40 UTC on 12-09), so they traded live under those rules and are kept.
  - No armed entry filter changed after DL 694; DL 695–715 are research, UI or scouts.

| sleeve | REAL | today's-stack blocks | DL 693 crash | DL 694 crowded | **kept** | in-sample (≤ 11-22 01:00) / **NEW** |
|---|---|---|---|---|---|---|
| EXH | 54 | 6 (BEAR80 4 · EARLY_SPIKE 2) | – | 5 | **43** | 5 / **38** (16 days) |
| WILLY_HT | 23 | 3 (BURST 2 · PRICE_CAP 1) | 8 | – | **12** | 5 / **7** (5 days) |
| DIST | 17 | 2 (CRASH_FUNDING) | – | – | **15** | secondary |
| FLATBASE | 14 | 0 | – | – | **14** | secondary |
| WILLY | 10 | 0 | 6 | – | **4** | not priceable (V2b exit) |

- **Re-pricing under today's exit** (frozen walk: EXH TP 7 % price, net = TP − 0.09; HT TP 6.063 % gross, booked at 5.973 net; stops as booked):
  - **EXH:** 2 in-sample fills needed it (a TP-10-era TP fill booked +9.95, and a stop at −7.42 that reached TP 7 first). The other TP fills already ran TP 7. Their booked % sits below 6.91 only because of funding, which the walk does not charge (see blind spots).
  - **HT:** the 4 in-sample TP-5 fills were re-walked, and all 4 reached TP 6. The NEW fills already ran TP 6.
- **HT TP convention:** config `frenzy_willy_ht_tp_pct` = 6.0 is a **net** level. `common.exit_specs` converts it to 6.063 gross (+ taker 0.045 + maker 0.018), and the engine books TP fills at ≈ +6.00 net (export max 6.01).
  - The frozen walk books 5.973 (gross − 0.09). That understates today by 0.027 per TP fill.
  - Sensitivity at net 6.00: HT today +3.46, CAPITULATION_LIQ +2.10, ½-TP +1.88. Nothing changes.
- **EXH TP check:** today's EXH TP is min(20 × ATR, 7). On every EXH fill the recorded `entry_exh_tp_pct` equals the cap (7 since 11-23, 10 before), so the 7 % walk is exact for these fills.

## ① EXH — kept REAL fills (one size $6,000/fill; Δ = rule − today; CI = 90 % day-block bootstrap)
| scope | exit | N | WR | avg % | $ | hold | fired | TP-7 winners cut | stops saved | Δ avg (90 % CI) | LOO Δ range | days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | **today (TP 7)** | 43 | 58 % | **+1.41** | +$3,632 | 3.4 h | – | – | – | – | – | 18 |
| ALL | **CAPITULATION_LIQ** | 43 | 63 % | +0.85 | +$2,188 | 2.3 h | 20 | 18 | 2 | **−0.56 (−1.10 … +0.17)** | −0.82 … −0.49 | 18 |
| ALL | ½-TP (3.5 %) | 43 | 65 % | +0.64 | +$1,639 | 0.9 h | 26 | 21 | 3 | −0.77 (−1.46 … +0.05) | −1.03 … −0.71 | 18 |
| ALL | BOOK_FLIP | 43 | 60 % | +1.19 | +$3,070 | 2.5 h | 10 | 7 | 1 | −0.22 (−0.66 … +0.25) | −0.41 … −0.14 | 18 |
| ALL | LH2 | 43 | 63 % | +1.07 | +$2,772 | 1.4 h | 16 | 12 | 2 | −0.33 (−0.93 … +0.28) | −0.56 … −0.26 | 18 |
| ALL | TAKER_FADE (best secondary) | 43 | 63 % | +1.21 | +$3,131 | 1.2 h | 15 | 11 | 2 | −0.19 (−0.73 … +0.41) | −0.45 … −0.12 | 18 |
| NEW | **today** | 38 | 55 % | **+1.08** | +$2,463 | 3.1 h | – | – | – | – | – | 16 |
| NEW | **CAPITULATION_LIQ** | 38 | 61 % | +0.57 | +$1,308 | 1.9 h | 18 | 16 | 2 | **−0.51 (−1.08 … +0.26)** | −0.80 … −0.42 | 16 |
| NEW | ½-TP | 38 | 63 % | +0.43 | +$986 | 1.0 h | 22 | 18 | 3 | −0.65 (−1.42 … +0.30) | −0.94 … −0.57 | 16 |
| NEW | BOOK_FLIP | 38 | 58 % | +0.84 | +$1,915 | 2.3 h | 9 | 7 | 1 | −0.24 (−0.72 … +0.31) | −0.46 … −0.16 | 16 |
| NEW | LH2 | 38 | 61 % | +0.77 | +$1,759 | 1.4 h | 14 | 11 | 2 | −0.31 (−1.00 … +0.40) | −0.57 … −0.22 | 16 |

- 26 of 43 fills reached +3.5 % before today's exit. Every one of the other 13 secondary rules (AGAINST_BURST, OI_NO_NEW_MONEY, PREMIUM_FADE, the price controls, …) is also ≤ today. The largest single fill carries ≤ 17 % of the CAPITULATION_LIQ Δ.
- Unfiltered (all 54 REAL, for reference only): today +0.35, CAPITULATION_LIQ +0.02, ½-TP −0.15. Same order.
- **Funding check:** the walk books TP fills at 6.91, but those fills actually paid −0.50 % funding on average (worst −2.73). Suppose the early exit avoided ALL the funding of every TP fill it cut, a best case for the signal. CAPITULATION_LIQ would still trail today: Δ −0.41 (ALL) / −0.37 (NEW). TAKER_FADE would tie (−0.01 / 0.00).

## ② WILLY_HT — kept REAL fills
| scope | exit | N | WR | avg % | $ | hold | fired | TP-6 winners cut | stops saved | Δ avg (90 % CI) | LOO Δ range | days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | **today (TP 6)** | 12 | 75 % | **+3.44** | +$2,475 | 0.9 h | – | – | – | – | – | 6 |
| ALL | **CAPITULATION_LIQ** | 12 | 75 % | +2.09 | +$1,508 | 0.7 h | 6 | **6 of 7 armed** (9 TP-6 winners in all) | 0 | **−1.34 (−1.91 … −0.87)** | −1.47 … −1.20 | 6 |
| ALL | ½-TP (+3.03 %) | 12 | 75 % | +1.88 | +$1,350 | 0.7 h | 7 | 7 of 7 | 0 | −1.56 (−2.23 … −1.15) | −1.70 … −1.43 | 6 |
| ALL | LH2 | 12 | 75 % | +3.02 | +$2,173 | 0.9 h | 2 | 2 | 0 | −0.42 (−0.99 … 0) | −0.46 … −0.22 | 6 |
| ALL | BOOK_FLIP | 12 | 75 % | +3.44 | +$2,475 | 0.9 h | 0 | 0 | 0 | 0 | – | 6 |
| NEW | **today** | 7 | 71 % | **+3.06** | +$1,284 | 0.5 h | – | – | – | – | – | 5 |
| NEW | **CAPITULATION_LIQ** | 7 | 71 % | +1.60 | +$670 | 0.4 h | 4 | **4 of 5** | 0 | **−1.46 (−2.18 … −0.55)** | −1.71 … −1.25 | 5 |
| NEW | ½-TP | 7 | 71 % | +1.22 | +$513 | 0.3 h | 5 | 5 of 5 | 0 | −1.84 (−2.49 … −1.15) | −2.14 … −1.63 | 5 |

- **What it means:** among the kept HT fills, every one that reached +3 % went on to TP 6. The 3 stops never reached +3 %, so an early exit had nothing to rescue and could only cut winners.
- Liquidations print on the way up, not at the top. CAPITULATION_LIQ behaves like "close at +3" with a few minutes' delay.
- **Unfiltered (22 HT, for reference only):** CAPITULATION_LIQ +0.66 vs today +0.02.
  - The "gain" comes from 4 rescued stops, all on fills today's filters now block (2 BURST, 1 PRICE_CAP, 1 DL 693 MARKET_CRASH).
  - On NEW unfiltered fills it reverses: −0.69 vs −0.46.
  - This is the 11-22 HT result, and it does not survive today's filters.
- This agrees with the 49-fill master (TP +3: −0.73 %/fill, DL 608).

## Other sleeves (secondary, not pre-registered; booked-exit basis, no re-price)
- **DIST** (15 kept): CAPITULATION_LIQ +1.31 and ½-TP +1.20 vs booked +0.58 (8 fills changed).
  - DIST's arming level is ½ of each row's ATR TP, or 2.5 % when the row has no linked TP. The CAPITULATION_LIQ gain matches ½-TP, so there is no order-flow edge over taking profit earlier.
  - This was not pre-registered. Freezing it now would be the in-sample trap; at most it is a DIST TP-level question for its own review.
- **SHADOW DIST** (1,037 signals, 21 days): ½-TP +0.40 (95 % CI +0.16 … +0.67), CAPITULATION_LIQ +0.16 (0 … +0.31). Again the gain is the ½-TP, not the order flow.
- **FLATBASE** (14 kept): booked −3.86; the best rule is LH2 at −2.70. Every exit stays deeply negative, so this is an entry problem (DL 692/704), not an exit one.
- **WILLY** (4 kept, 3 with a panel): its V2b exit cannot be priced (spike-high target, late TP, runner trail), so this is not interpretable.
- **SHADOW EXH / HT** (priced blocked signals, today's exits, signals file built 12-10 09:17):
  - EXH 1,131: CAPITULATION_LIQ −0.05 (95 % CI −0.15 … +0.04), BOOK_FLIP +0.02, ½-TP +0.05.
  - HT 57: CAPITULATION_LIQ −0.06, BOOK_FLIP −0.12, ½-TP +0.19 (95 % CI −0.46 … +0.99).
  - The 11-22 SHADOW hints are gone.

## ③ Full-book / positioning variables — pre-registered list only (recorded from 2026-11-21 22:00 UTC, DL 611; NOT tested)
- **Full book:**
  - `fb_spread_bps`
  - `fb_reach_bid_pct` / `fb_reach_ask_pct`
  - depth `fb_{bid,ask}_usd_{01,02,05,1,2,5}` (±0.1 … ±5 %)
  - walk cost `fb_cost_{buy,sell}_{1000,3000,6000,10000,25000}`
- **Open interest:** `oi`, `oi_chg_1m`, `oi_chg_5m`.
- **Positioning:** `top_ls_acct`, `top_ls_pos`, `global_ls_acct`, `taker_bs_ratio` (+ `ratio_ts`).
- **Proposed form for any future test:** the same frozen machinery and arming (≥ ½ TP). Each variable oriented to the trade side, as {level, 3-min change, ratio to in-trade median}, with thresholds at the label-blind 20/80 % quantiles.
- **Bar:** beat today AND ½-TP on kept REAL fills, with a day-block CI excluding 0.
- **Advice:** test only if a new theory names one of these. Two reads have now shown that, on these sleeves, an exit below TP mostly sells winners.

## Blind spots
- **CI labels:** REAL tables use a 90 % day-block CI; the SHADOW / DIST rows use the vs_real_exit day CI (95 %).
- **Not saved to files:** the funding check, the unfiltered rows and the 77,011 look-ahead count come from stdout of the run (reproducible by re-running the chain).
- **REAL N is small:** EXH 43 fills on 18 days; HT 12 fills on 6 days. The HT CI rests on 6 day-blocks.
- **Funding is not charged to the re-priced TP or to the signal exits.** It is bounded above: the conclusion holds even in the signal's best case.
- **Intrabar order:** TP before stop is read from bar extremes on 1m.
- **Exit cost:** the early exit pays 2 × taker + measured book slippage (0.10 % default). The resting TP pays no slippage.
- **The liquidation stream is a sample.**
- **HT TP sensitivity:** the frozen walk books 5.973 vs the engine's 6.00 (sensitivity above).
- **HT re-walks** of TP-5 fills: ≤ 30 bars past the booked exit, and signals are evaluated only inside the booked life (4 in-sample fills).
- **The kept-fill filter** relies on the B28 re-simulation plus the 693/694 state files. A fill's own stamps were not re-checked against them.
- **Peak-precision layer** (`route_b_peak_1210_eval` / `posthoc` / `tables_md`, secondary): re-run on kept REAL fills and SHADOW.
  - No pre-registered variable reaches the observe bar (precision ≥ 60 % on ≥ 15 episodes over ≥ 8 windows). Best REAL rows: DIST PREMIUM_FADE 0.44 on 16 episodes; EXH CAPITULATION_LIQ 0.19 on 42 (null q95 0.15); HT CAPITULATION_LIQ 0.10 on 10.
  - Exhaustive screen, 8,536 tests per sleeve × cohort: 4 cells sit above the family-wise null q95.
    - EXH REAL `liq_opp3_rel` (5 episodes, 0.40)
    - DIST REAL funding × OI (5 episodes)
    - DIST SHADOW `liq_opp3_rel` (60 and 36 episodes, 0.38 / 0.36)
  - All 4 are far below the 60 % bar and are not exits. They are logged as screen output only, not as observe lines.

## Files
- Scripts:
  - Frozen copies: `scripts/route_b_peak_1210_{data,eval,lagcheck,posthoc,tables_md,vs_real_exit,wr_table,reprice_today}.py`. Diff vs the 11-21/22 originals: header line, output paths/names and imports only. Plus one plumbing fix in `_data` (the hour-cache key strips the new `.v2` tag and dedups v1/v2 twins; without it the post-11-22 hours do not load and 11-19..22 would double-count liquidations).
  - New, research only: `scripts/route_b_peak_1210_kept.py` (kept-fill filter) and `scripts/route_b_peak_1210_reread_report.py` (tables, CI, LOO, sensitivity).
- Outputs:
  - `reports/ROUTE_B_PEAK_REREAD_2026-12-10_{fills,fills_sensitivity,table,table_sensitivity}.csv`
  - `_vs_real_exit{,_trades,_wr,_today,_today_summary}.csv`
  - `_study_*` (peak layer)
  - `reports/ROUTE_B_SIGNALS_data/peak_1210/` (panels, `panels_all.pkl` unfiltered, `kept_filter.csv`, `kept_meta.json`)
