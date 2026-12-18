# 📡 Route B weekly research scan — 2026-12-18 (HOLDOUT status)

Data to 2026-12-18 12:00:00+00:00 (loader run 2026-12-18T12:29:32+00:00) · DESIGN 11-19 23:23 → 12-07 · HOLDOUT ≥ 2026-12-07 · SURVIVORS frozen 2026-12-11T15:40:14+00:00 at 91d3faeb · research only, alert only — nothing arms. Summaries only (Addendum 2).

## §0 · What has already been seen (disclosure, repeated in every scan report)

| Already seen | Where | Consequence |
|---|---|---|
| 18 closed fills: state at entry and during the trade | ROUTE_B_REPORT 11-21 / 11-23 §2 | REAL-fill rows are **descriptive only**, never a DESIGN input |
| Imbalance (`imb_05`) and taker-buy share vs the next 1 / 5 / 15 min, every hot coin, on **11-20, 11-21 and 11-22**. Imbalance had t up to +4.9 on 11-21. High buy share was followed by lower prices, the same sign in 24 of 24 hours | route_b_daily first view §③ | **Every variable built from `imb_05` or taker share is HOLDOUT-only**: H3, H5, S1-c, S4-b, and any Q1 variable of those families. Their DESIGN results are printed but never count |
| The daily first view **keeps running** (daily_report.py → first_view) and keeps reading those two variables | route-b-daily-health task | Same rule. It does not read any other Route B variable |
| Taken vs blocked net, WR, MFE and MAE per gate, on the loader's priced signals | ROUTE_B_SIGNALS 11-21 / 11-22 §5 (printed on every build) | These are gate-level outcomes, not Route B variables. **The Q1 cohort excludes core-rule blocks (§2)**, so no rule gate is re-tested through a proxy |
| Priced refusals: WILLY / HT FAILED_SPIKE (frozen KEEP); DIST NOT_VSW / VOL24 / POS_CHG / RSI1H; EXH VOL24 / VOL_DECAY / NO_SPOT | DL 628, DL 630 | Gate-level outcomes, same treatment. S5's sample starts at the DL 630 commit |
| Base rates of the EXH (62), DIST (77) and HT (7) SHADOW cohorts, and order-flow EXIT signals on them | DL 626 (PEAK_STUDY, PEAK_VS_REAL_EXIT) | Exits stay with **DL 626's own pre-registered re-read**. They are not re-tested here |
| The 11-18 → 11-22 batch re-priced; positioning at entry → fast stop (backtest) | DL 627, not supported | S2-c is a pre-declared re-test with a low prior |
| ENSO 11-21 (OI rising into a squeeze) and BLESS 11-21 (a short after a −21 % crash) | ROUTE_B_REPORT §2b | **S1-b and S2-a are HOLDOUT-only.** They were built from DESIGN-day cases |
| H1 / H2 / H5 / H6 on 3.4 years of klines and metrics, **including OI-falling legs** (dOI ≤ −3 % / −1 %): all **REFUTED** | NEWSLEEVE 11-21 | Low prior. The only new leg is the **book-depth** condition (§5) |
| DIST after a crash (refuted and reversed on 1,547 fills), DIST thin book, DL 602's 112 variables (no filter) | DL 612 area, DIST_AFTERCRASH / DIST_THIN, DL 602 | S2-a and S2-b have **low priors** (stated) |
| H1–H7 trigger counts per day | ROUTE_B_REPORT §4 | Counts only. H outcomes have never been printed |

Interim Q3 looks (Addendum 6 — every H outcome up to each cut-off counts as SEEN): ROUTE_B_INTERIM_Q3_2026-11-24.md. H4 study: reports/H4_ASK_VACUUM_STUDY_2026-11-24.md (Addenda 8–9).

## Coverage and blind spots

| sleeve | mark (book at entry) | DESIGN cohort (labelled) | HOLDOUT cohort (labelled) | Q1 variables | own-read (< 50 % scored) | not testable |
|---|---|---|---|---|---|---|
| EXH | 🟢 | 153 (153) | 127 (127) | 78 | 3 | 6 |
| DIST | 🟢 | 148 (148) | 108 (108) | 77 | 1 | 7 |
| FLATBASE | 🟢 | 42 (41) | 10 (10) | 69 | 0 | 15 |
| WILLY_HT | 🟢 | 78 (78) | 43 (43) | 69 | 0 | 15 |
| no-spot (S5) | 🟢 | 358 (55) | 255 (55) | – | – | – |

Blind spots: plain FRENZY_WILLY is **UNTESTABLE** (V2b exit not priceable — §1); market (mk_*) columns are Q4 only; variables never scored or constant are listed per sleeve in SURVIVORS.json (`skipped`). Low-coverage variables are screened on their scored rows only (they stay in the family).

## Status (every line)

| status | line | DESIGN effect after the 30–50 % haircut | HOLDOUT N (sides · days) | HOLDOUT effect | CI 95 % | why |
|---|---|---|---|---|---|---|
| ⚪ screen | `Q1\|EXH` family: 10651 tests at the floor of 12185 · bar max \|t\| +8.19 · 0 survived DESIGN | – | – | – | – | – |
| ⚪ screen | `Q1\|DIST` family: 11079 tests at the floor of 11878 · bar max \|t\| +6.33 · 0 survived DESIGN | – | – | – | – | – |
| ⚪ screen | `Q1\|FLATBASE` family: 5028 tests at the floor of 9535 · bar max \|t\| +2.96 · 0 survived DESIGN | – | – | – | – | – |
| ⚪ screen | `Q1\|WILLY_HT` family: 7444 tests at the floor of 9540 · bar max \|t\| +4.68 · 0 survived DESIGN | – | – | – | – | – |
| ⚪ UNTESTABLE | `Q2\|S1a` | – | – | – | – | below the DESIGN floor — never read on HOLDOUT |
| ⚪ COLLECTING · HOLDOUT-only line | `Q2\|S1b` | – | 18/108 · 1/11 d | – | – | §4: judged on HOLDOUT only, predicted sign |
| 🔴 FAILED | `Q2\|S1c` | – | 26/101 · 10/11 d | +0.115 | -0.060 … +0.274 | CI includes 0 |
| ⚪ COLLECTING · HOLDOUT-only line | `Q2\|S2a` | – | 8/100 · 7/11 d | – | – | §4: judged on HOLDOUT only, predicted sign |
| 🔴 CONTRADICTED | `Q2\|S2b` | -7.9 … -5.6 pp | 63/26 · 11/10 d | +0.074 | -0.062 … +0.240 | < 50 % of DESIGN; CI includes 0; NET disagrees; leave-one-out; one pair / day carries ≥ 50 %; wrong sign |
| 🔴 CONTRADICTED | `Q2\|S2c` | -2.0 … -1.5 pp | – | – | – | NET points the other way (§3) — dropped |
| ⚪ UNTESTABLE | `Q2\|S3a` | – | – | – | – | below the DESIGN floor — never read on HOLDOUT |
| ⚪ UNTESTABLE | `Q2\|S3b` | – | – | – | – | below the DESIGN floor — never read on HOLDOUT |
| 🔴 CONTRADICTED | `Q2\|S4a` | -1.7 … -1.2 pp | – | – | – | DESIGN effect against the predicted direction — dropped |
| ⚪ COLLECTING · HOLDOUT-only line | `Q2\|S4b` | – | 2/41 · 2/11 d | – | – | §4: judged on HOLDOUT only, predicted sign |
| 🔴 CONTRADICTED | `Q2\|S5` | -5.3 … -3.8 pp | – | – | – | NET points the other way (§3) — dropped |
| 🔴 FAILED | `Q3\|H4_ask_vacuum` | +0.1 … +0.2 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H4_ask_vacuum\|c` | +0.3 … +0.4 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H4_bid_vacuum` | -0.1 … -0.1 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H4_bid_vacuum\|c` | +0.3 … +0.4 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H5_taker_buy_climax` | – | 1281 · 11 d | -0.540 | -0.658 … -0.418 | mean / CI; Δ vs control CI; Kelly@floor; one pair / day carries ≥ 50 %; leave-one-out; fails without book_unwalkable rows |
| 🔴 FAILED | `Q3\|H5_taker_sell_climax` | – | 1932 · 11 d | -0.406 | -0.501 … -0.314 | mean / CI; Δ vs control CI; Kelly@floor; one pair / day carries ≥ 50 %; leave-one-out; fails without book_unwalkable rows |
| 🔴 FAILED | `Q3\|H3_imb_ask_heavy_thin` | – | 561 · 11 d | -0.464 | -0.625 … -0.289 | mean / CI; Δ vs control CI; Kelly@floor; one pair / day carries ≥ 50 %; leave-one-out; fails without book_unwalkable rows |
| 🔴 FAILED | `Q3\|H3_imb_bid_heavy_thin` | – | 423 · 11 d | -0.276 | -0.485 … -0.086 | mean / CI; Δ vs control CI; Kelly@floor; one pair / day carries ≥ 50 %; leave-one-out; fails without book_unwalkable rows |
| 🔴 FAILED | `Q3\|H7a_oi_flush_dump` | -0.1 … -0.1 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H7a_oi_flush_dump\|c` | +0.0 … +0.0 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H7b_oi_flush_pump` | -0.2 … -0.1 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H7b_oi_flush_pump\|c` | +1.2 … +1.7 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H7c_oi_build_pump` | +0.1 … +0.2 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H7c_oi_build_pump\|c` | -0.1 … -0.1 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H1_liq_long_cascade` | +0.2 … +0.3 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H1_liq_long_cascade\|c` | -0.0 … -0.0 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H2_liq_short_squeeze` | +0.2 … +0.3 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H2_liq_short_squeeze\|c` | +0.4 … +0.5 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H6_funding_ge_+0.1pct` | +0.5 … +0.7 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H6_funding_ge_+0.1pct\|c` | +0.5 … +0.7 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H6_funding_le_-0.5pct` | +0.0 … +0.0 % | – | – | – | Δ ≤ the family bar |
| 🔴 FAILED | `Q3\|H6_funding_le_-0.5pct\|c` | -0.1 … -0.1 % | – | – | – | Δ ≤ the family bar |
| ⚪ COLLECTING | `Q4\|EXH` — 16 market lines (8 S0 variables × sign / tercile) | – | fewest days on the smaller side: 0 (needs 10) | – | – | – |
| ⚪ COLLECTING | `Q4\|DIST` — 16 market lines (8 S0 variables × sign / tercile) | – | fewest days on the smaller side: 0 (needs 10) | – | – | – |
| ⚪ COLLECTING | `Q4\|FLATBASE` — 16 market lines (8 S0 variables × sign / tercile) | – | fewest days on the smaller side: 0 (needs 10) | – | – | – |
| ⚪ COLLECTING | `Q4\|WILLY_HT` — 16 market lines (8 S0 variables × sign / tercile) | – | fewest days on the smaller side: 0 (needs 10) | – | – | – |
| 🔴 FAIL | `H4 frozen H4-T` (Addendum 9) | – | – | – | – | – |
| 🔴 FAIL | `H4 frozen H4-B` (Addendum 9) | – | – | – | – | – |
| ⚪ UNTESTABLE | `FRENZY_WILLY` (plain) | – | – | – | – | V2b exit not priceable |

## EXH

**BTC daily-trend split (descriptive)**

| BTC 1 d EMA50 vs EMA200 | N | days | WORKED | avg NET % |
|---|---|---|---|---|
| bear | 127 | 11 | 72 % | -0.19 |

**Path decomposition (entry × exit ①, descriptive)**

| group | N | Σ NET % |
|---|---|---|
| CAPTURED | 41 | +245.68 |
| GAVE_BACK | 42 | -187.58 |
| LEFT_ON_TABLE | 8 | +28.29 |
| NEVER_WORKED | 24 | -59.68 |
| STOPPED_RECOVERED | 12 | -50.80 |

**Q5 · cost and capacity — rows today's stack keeps (N 82; summaries only)**

| item | median |
|---|---|
| entry slip % (loader) | 0.030 (n 82) |
| exit slip % (loader) | 0.089 (n 82) |
| journal model slip % | – (n 0) |
| full-book $6k sell cost (bps) | 11.898 (n 32) |
| full-book $6k buy cost (bps) | 11.190 (n 32) |
| bid $ within 0.5 % (20-level) | 21133.995 (n 82) |
| ask $ within 0.5 % (20-level) | 21381.300 (n 82) |
| bid $ within 0.5 % (full book) | 24321.910 (n 32) |
| ask $ within 0.5 % (full book) | 26213.875 (n 32) |
| cost source | lower-bound cost 48, full_book 26, no_book_leg 8 |

## DIST

**BTC daily-trend split (descriptive)**

| BTC 1 d EMA50 vs EMA200 | N | days | WORKED | avg NET % |
|---|---|---|---|---|
| bear | 108 | 11 | 88 % | -0.23 |

**Path decomposition (entry × exit ①, descriptive)**

| group | N | Σ NET % |
|---|---|---|
| CAPTURED | 32 | +275.81 |
| GAVE_BACK | 57 | -288.30 |
| LEFT_ON_TABLE | 6 | +38.75 |
| NEVER_WORKED | 7 | -26.92 |
| STOPPED_RECOVERED | 6 | -24.19 |

**Q5 · cost and capacity — rows today's stack keeps (N 13; summaries only)**

| item | median |
|---|---|
| entry slip % (loader) | 0.000 (n 13) |
| exit slip % (loader) | 0.128 (n 13) |
| journal model slip % | – (n 0) |
| full-book $6k sell cost (bps) | 14.950 (n 11) |
| full-book $6k buy cost (bps) | 13.194 (n 11) |
| bid $ within 0.5 % (20-level) | 17098.051 (n 13) |
| ask $ within 0.5 % (20-level) | 19040.189 (n 13) |
| bid $ within 0.5 % (full book) | 20099.070 (n 11) |
| ask $ within 0.5 % (full book) | 20643.030 (n 11) |
| cost source | full_book 9, no_book_leg 4 |

## FLATBASE

**BTC daily-trend split (descriptive)**

| BTC 1 d EMA50 vs EMA200 | N | days | WORKED | avg NET % |
|---|---|---|---|---|
| bear | 10 | 7 | 80 % | -3.53 |

**Path decomposition (entry × exit ①, descriptive)**

| group | N | Σ NET % |
|---|---|---|
| CAPTURED | 5 | +24.42 |
| GAVE_BACK | 3 | -33.90 |
| NEVER_WORKED | 1 | -10.64 |
| STOPPED_RECOVERED | 1 | -15.21 |

**Q5 · cost and capacity — rows today's stack keeps (N 3; summaries only)**

| item | median |
|---|---|
| entry slip % (loader) | 0.000 (n 3) |
| exit slip % (loader) | 0.000 (n 3) |
| journal model slip % | – (n 0) |
| full-book $6k sell cost (bps) | 9.521 (n 3) |
| full-book $6k buy cost (bps) | 12.209 (n 3) |
| bid $ within 0.5 % (20-level) | 31109.330 (n 3) |
| ask $ within 0.5 % (20-level) | 30797.010 (n 3) |
| bid $ within 0.5 % (full book) | 31075.750 (n 3) |
| ask $ within 0.5 % (full book) | 31035.330 (n 3) |
| cost source | no_book_leg 2, full_book 1 |

## WILLY_HT

**BTC daily-trend split (descriptive)**

| BTC 1 d EMA50 vs EMA200 | N | days | WORKED | avg NET % |
|---|---|---|---|---|
| bear | 43 | 11 | 81 % | +0.27 |

**Path decomposition (entry × exit ①, descriptive)**

| group | N | Σ NET % |
|---|---|---|
| CAPTURED | 13 | +76.73 |
| GAVE_BACK | 15 | -67.43 |
| LEFT_ON_TABLE | 7 | +41.45 |
| NEVER_WORKED | 5 | -24.30 |
| STOPPED_RECOVERED | 3 | -14.73 |

**Q5 · cost and capacity — rows today's stack keeps (N 12; summaries only)**

| item | median |
|---|---|
| entry slip % (loader) | 0.000 (n 12) |
| exit slip % (loader) | 0.000 (n 12) |
| journal model slip % | – (n 0) |
| full-book $6k sell cost (bps) | 9.738 (n 11) |
| full-book $6k buy cost (bps) | 9.527 (n 11) |
| bid $ within 0.5 % (20-level) | 15199.650 (n 12) |
| ask $ within 0.5 % (20-level) | 17432.965 (n 12) |
| bid $ within 0.5 % (full book) | 35115.130 (n 11) |
| ask $ within 0.5 % (full book) | 32126.820 (n 11) |
| cost source | no_book_leg 8, full_book 4 |

## no-spot (S5, DL 630 cohort)

HOLDOUT rows 255 (labelled 55).

## Triggers (Q3, Addendum 4 order)

Family bar (DESIGN, Addendum 7): Δ +2.36 net % · order (eligible base openers per day over DESIGN, frozen): H4 288.2/day, H5 248.4/day, H3 72.8/day, H7 31.2/day, H1 18.9/day, H2 11.3/day, H6 7.6/day

| key | status | cell | DESIGN eligible N · days | HOLDOUT eligible N · days · separate windows |
|---|---|---|---|---|
| H4_ask_vacuum | 🔴 FAILED | tp3_sl5 | 2373 · 17 | – · – · – |
| H4_ask_vacuum\|c | 🔴 FAILED | tp3_sl3 | 280 · 15 | – · – · – |
| H4_bid_vacuum | 🔴 FAILED | tp3_sl1 | 2534 · 17 | – · – · – |
| H4_bid_vacuum\|c | 🔴 FAILED | tp3_sl5 | 328 · 16 | – · – · – |
| H5_taker_buy_climax | 🔴 FAILED | tp2_sl2 | 1633 · 17 | 1281 · 11 · 735 |
| H5_taker_sell_climax | 🔴 FAILED | tp2_sl2 | 2597 · 17 | 1932 · 11 · 846 |
| H3_imb_ask_heavy_thin | 🔴 FAILED | tp2_sl2 | 625 · 17 | 561 · 11 · 417 |
| H3_imb_bid_heavy_thin | 🔴 FAILED | tp2_sl2 | 614 · 17 | 423 · 11 · 337 |
| H7a_oi_flush_dump | 🔴 FAILED | tp3_sl1 | 237 · 16 | – · – · – |
| H7a_oi_flush_dump\|c | 🔴 FAILED | tp3_sl1 | 48 · 14 | – · – · – |
| H7b_oi_flush_pump | 🔴 FAILED | tp5_sl5 | 73 · 15 | – · – · – |
| H7b_oi_flush_pump\|c | 🔴 FAILED | tp5_sl5 | 20 · 12 | – · – · – |
| H7c_oi_build_pump | 🔴 FAILED | tp3_sl5 | 161 · 15 | – · – · – |
| H7c_oi_build_pump\|c | 🔴 FAILED | tp3_sl1 | 23 · 10 | – · – · – |
| H1_liq_long_cascade | 🔴 FAILED | tp2_sl5 | 322 · 17 | – · – · – |
| H1_liq_long_cascade\|c | 🔴 FAILED | tp1_sl5 | 45 · 15 | – · – · – |
| H2_liq_short_squeeze | 🔴 FAILED | tp5_sl5 | 192 · 17 | – · – · – |
| H2_liq_short_squeeze\|c | 🔴 FAILED | tp3_sl5 | 65 · 13 | – · – · – |
| H6_funding_ge_+0.1pct | 🔴 FAILED | tp3_sl5 | 58 · 16 | – · – · – |
| H6_funding_ge_+0.1pct\|c | 🔴 FAILED | tp5_sl5 | 27 · 13 | – · – · – |
| H6_funding_le_-0.5pct | 🔴 FAILED | tp1_sl2 | 72 · 17 | – · – · – |
| H6_funding_le_-0.5pct\|c | 🔴 FAILED | tp1_sl1 | 55 · 16 | – · – · – |

## Market (Q4, day units, HOLDOUT only)

Complete HOLDOUT days: 11. Lines: 4 sleeves × 8 S0 variables × 2 granularities, each two-sided with no correction across lines (as frozen) — about 3 false CI exclusions are expected by chance, so a Q4 pass is only ever a sleeve on/off OBSERVE line.

