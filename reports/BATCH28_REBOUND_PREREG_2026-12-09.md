# Shorts in a market REBOUND — EXH + DIST, pre-registered 2026-12-09 (before any rebound number was computed)

**Operator (B28 review):** "On EXH, the opposite of the crash is interesting, the shorts on rebound! same in Dist." B28 on today's rules: EXH rebound 12-05 → 15 · 4 W · −2.21 · −20 % of the account; DIST 3 · 1 W.

**Theory (mirror of DL 693).** EXH / DIST short a single coin's exhausted pump. In a market-wide relief rally after a crash, shorts across the market are covered at once and every alt is lifted with BTC (correlation → 1, forced short covering, dip buyers) — a coin short has the whole market's bid against it. In a calm / falling market the coin's own exhaustion decides.

**REBOUND (frozen; closed BTCUSDT / ETHUSDT perp bars before the entry):** ① BTC 1h close ≥ 5 % above its 24 h low (1h lows) ∧ ② BTC 1h close above its 1h EMA50 ∧ ③ BTC daily EMA50 < EMA200 (a relief rally inside a bear market) ∧ (④ BTC 24 h realised vol ≥ 2 × its 30-day median ∨ ⑤ ETH ≥ 5 % above its 24 h low).
Also reported (context, not the decision): each leg removed in turn (ablation) and the "any market" variant without ③.

**Cohorts:** EXH backtest on today's exit (reports/BATCH28_REVIEW_2026-11-27_data/runner_bt_exh_1129.pkl, TP 7 / SL ≤ 6 / 24 h, with today's BEAR80 (> 80 bearish) and EARLY_SPIKE (< 0.5 h) blocks applied) · DIST backtest (reports/DIST_WL_2026-11-18_trades.csv.gz, net_LIVE = today's exit; its own blocks + DIST_CRASH_FUNDING applied) · real B28 fills on today's stack (reports/BATCH28_REVIEW_2026-12-09_data/today_stack.csv).

**Read:** zone vs rest per sleeve and cohort; per half-year; day-clustered 90 % CI of zone − rest; windows (gaps > 6 h) and windows net positive.
**SUPPORTED** only if, per sleeve: backtest zone avg < rest with the 90 % CI upper bound < 0, the same sign in ≥ 2 of the half-years with ≥ 3 zone trades, and the real fills agree in sign. Else not supported (observe at most). A block still needs the operator's call (window N, haircut, theory).

## Part 2 — the 12-05 → 12-09 EXH losers: macro vs pair, theory first (written 2026-12-09 13:47 UTC, after Part 1 refuted the REBOUND state, before any Part 2 number)
**Operator:** "re think based on theory first, and what happened in the period of those losers, if it's a macro variable, or pair level variable."
**Facts already known (BTC report, not outcomes):** BTC base 46–48.75k after the 40.8k low; 1h EMA13 > EMA50 from 12-07 01:00; BTC funding negative 12-07 (first since 11-21); long/short accounts ≈ 2; taker buyers 1.05–1.27; EXH entries' bearish breadth ≈ 28 %.
**Theory:** an exhausted-pump short fails when something keeps bidding the coin — market-wide (a squeeze of crowded shorts as the market recovers after a capitulation) or coin-level (shorts piling into this coin).
**Frozen candidates (each a zone vs rest, at the entry):**
- M1 market crowded short: BTCUSDT perp's last funding settlement before the entry < 0.
- M2 post-crash recovery: BTC ≥ 20 % under its 30-day high (closed days) ∧ BTC 1h EMA13 > EMA50 (closed hours).
- P1 coin crowded short: the coin's entry funding < 0 (prior DL 602 / 627: not a separator — re-read only).
- P2 coin OI rising into the entry: EXH_SQUEEZE_RISING as registered (DL 674) — read from its scout, not re-defined.
**Read:** first a descriptive table of the B28 12-05 → 12-09 EXH fills vs the other B28 EXH fills on every candidate (no verdict from it), then M1 / M2 on the EXH and DIST backtests (zone vs rest, half-years, day-clustered 90 % CI, windows). Same SUPPORTED bar as Part 1, per candidate and sleeve; 2 macro candidates × 2 sleeves = 4 reads (stated multiplicity).

## Part 3 — the 10 EXH fills 12-05 → 12-09 the crowded-short rule keeps (written 2026-12-09 14:17 UTC, after reading those 10 fills' stamps — IN-SAMPLE on B28; the backtest is the test)
**Operator:** "there is nothing else here in these 10 remaining?" Among the 10 (4 W / 6 L), BTC's 5m RSI at entry separated perfectly (W 51.5–57.3, L 63.9–70.1); hours since the spike W 5.3–22.8, L 0.8–6.6.
**Theory:** a coin short opened while BTC itself is pushing up (short-term overbought) is lifted with the market before the coin's exhaustion plays out.
**Frozen candidates (backtest only decides):** B1 BTC 5m RSI of the last closed bar ≥ 60 at the EXH entry (the engine's RSI, entry_feature_factory) · B3 hours since the spike < 6. Same SUPPORTED bar as Part 1 (90 % CI upper < 0, half-years, real agrees — here in-sample by construction). 2 tests.
