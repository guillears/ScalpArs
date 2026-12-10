# DIST_CRASH_FUNDING — funding-interval normalisation · PRE-REGISTRATION (2026-12-10, written before any outcome was read)

Research only. Trigger (in-sample, EXCLUDED from evidence, reported apart): SHELLUSDT DIST short 2026-12-10 16:00 UTC, BTC −36.6 % off its
30 d high, funding +0.0046 % on a 4 h coin (just under the +0.005 % cut), stopped −6.01 %.

## Facts fixed before outcomes (non-outcome checks)
- Binance funding F = P + clamp(I − P, ±0.05 %), I pro-rated by interval. Verified on 24,885 cached settlements (reports/.funding_cache/rates_*):
  modal rate 8 h = +0.0100 % (2,325 / 6,152) · 4 h = +0.0050 % (10,065 / 17,507) · 1 h = +0.00125 % (modal positive). Base = 0.01 % × interval / 8.
- Because base is linear in the interval, **R2 (per-8 h equivalent ≥ +0.01 %) ≡ R1 (funding − base ≥ 0)** — the same rule. Reported once (R1 = R2).

## Cohorts
- Backtest: reports/DIST_WL_2026-11-18_trades.csv.gz kept by RSI1h ≥ 74.07 (DL 651 loader: 1,536 fills), net = net_LIVE (Exit B, today's costs).
  Funding = fund_last (last SETTLED rate before entry, %). Zone = BTC prior-day close ≤ −20 % below its 30 d high (DIST_DEEP_DIVE.btc_dd).
- Real: B27 + B28 DIST fills (reports/BATCH28_REVIEW_2026-12-09_data/today_stack.csv, 19, as traded) + post-arm DIST_CRASH_FUNDING
  BLOCKED journal rows priced by the DL 651 scout pricer (Exit B, cached, 4 rows) + post-B28 fills in the 12-10 export except SHELL.
  Funding = entry_funding_rate / dist_funding_rate (premiumIndex at decision).
- Interval AT THE TIME = spacing of the last two fundingRate settlements before entry (Binance fundingRate history); fallback = spacing of
  the settlements around entry; fallback = current fundingInfo (8 h if unlisted). Fallback counts reported.
- Windows: crash episodes (zone days, gap > 3 days = new episode) and UTC days.

## Rules (in the BTC crash zone only; ties block, as today)
- R0 today: funding ≥ +0.005 %.
- R1 (= R2): funding − 0.01 % × interval/8 ≥ 0.

## Reads, per rule
blocked / kept N · WR · avg % · Σ %; episodes / days; top pair & top episode share of the blocked loss; window-clustered (episode and day)
bootstrap 95 % CI of the blocked mean; locked expectancy bar (WR < 35.6 %, avg < 0 at 95 % window bootstrap, ≥ 8 windows, no window ≥ 50 %
of loss, N ≥ 15); before → after at ONE size X = 0.5 × 0.24375 × 5 = 0.609375: DCR %/day, max DD, worst day — backtest (full + DESIGN < 2025-07-01
/ HOLDOUT ≥) and real; LOO (blocked mean dropping each episode); 30–50 % haircut on any gain. Changed-bucket fills R0 ≠ R1 listed in aggregate
(N · WR · avg by direction).

## Null
Family-wise, zone fills only: net shuffled across zone fills 2,000×; statistic = most negative blocked mean over {R0, R1}; p of the observed.

## Decision (frozen)
Switch to R1 only if ALL: R1 blocked cohort passes the bar without SHELL · R1 beats R0 on HOLDOUT (higher sleeve DCR after AND lower blocked mean)
· the changed-bucket fills point R1's way (un-blocked avg > 0 and/or newly-blocked avg < 0) on ≥ 15 changed fills. If the changed set is < 15
fills, or the reads split → INCONCLUSIVE → keep R0 + an observe line with R1 frozen as written here. Else keep R0.
