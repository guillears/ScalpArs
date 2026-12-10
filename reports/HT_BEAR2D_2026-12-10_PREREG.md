# HT × bearish market — five pre-registered 2D reads (2026-12-10) — PRE-REGISTRATION

Written before any outcome of these reads was computed. Follow-up to reports/HT_BREADTH_2026-12-10.md (1D breadth > 80 refuted:
real zone 8 · +3.66, backtest 29 · +1.28). Research only. Code: scripts/HT_BEAR2D_2026-12-10.py.

**Operator question:** "Why would a long be good in a bearish market? General reversal? Reversal of just that coin? There must be a 2D."

## Theories
- **A — general reversal.** A market flush that is exhausting is followed by a market bounce that lifts the coin. The HT dip-buy works
  when the flush is ending; it fails when the flush is still accelerating.
- **B — coin-specific strength.** The coin's spike demand is its own. A market flush only drags it temporarily if its buyers stay. HT
  works when the coin is holding up against the market (own buyers present, not just market beta) and the spike is fresh; it fails
  when the coin is simply moving with the market or its own demand has faded.

## Cohorts (unchanged from HT_BREADTH, same builders)
- **Real:** reports/BATCH28_REVIEW_2026-12-09_data/ht_cohort.csv kept rows (master B25 / B26 / B27 + B28 on today's HT filters,
  +6 / −4 / 24 h) + post-B28 HT fills from the 12-10 export, then MARKET_CRASH-kept. Reported as master, B28 + post, pooled.
- **Backtest:** HT_FILTER_THEORY_AUDIT_2026-11-28 BACKTEST rows on today's filters, crash-kept (336).
- One size 0.914 of the account for any before → after.

## Variables (frozen definitions)
| var | real fills | backtest |
|---|---|---|
| breadth zone | `entry_bear_pct` stamp > 80 | EXH_BREADTH rebuild (last closed 5m bar) > 80 |
| breadth direction Δbear | rebuild bear % at the last closed bar − rebuild bear % 6 bars (30 min) earlier (no stamp holds the past value; real B28+ fills need 5m klines fetched from Binance for the top ~100 perps) | same |
| BTC RSI zone / direction | `entry_btc_rsi` < 30; ΔRSI = `entry_btc_rsi` − `entry_btc_rsi_prev6` | Wilder RSI(14) on BTC 5m closes at the last closed bar; Δ vs 6 bars earlier (parity vs stamp reported) |
| coin relative strength RS | coin close[b0] / close[b0 − 12] − 1 minus BTC's same, in % (b0 = last 5m bar closed before the entry; 60 min) | same |
| alt corr | `entry_alt_corr24` stamp | rebuilt with scripts/study_ml_regime_wl_build.breadth_feats `br_corr24h_top20` (the stamp's frozen definition) |
| hours since spike | `entry_frenzy_hours` stamp | (entry bar open − spike bar open) / 1 h from reports/HT_WILLY_2026-11-20_data cohorts.pkl `HT_nodip.spike` |

⚠ Known definition mismatch (stated before results): `entry_alt_corr24` is NOT the coin's own correlation to BTC — it is the MARKET-WIDE
mean pairwise correlation of the top-20 alts' 5m returns over 24 h (services/alt_corr.py). B2 is run as specified (the stamp); the coin's
own 24 h correlation to BTC (288 closed 5m log returns, Pearson) is reported as **B2c, information only, outside the null family**.

## Cuts (fixed now; medians computed on the 336 crash-kept BACKTEST fills only, then applied unchanged to real fills)
| read | zone (the bearish condition) | split | theory-GOOD cell | theory-BAD cell |
|---|---|---|---|---|
| A1 | breadth > 80 | Δbear 0 (fixed) | Δbear ≤ 0 (flush easing) | Δbear > 0 (flush accelerating) |
| A2 | BTC 5m RSI < 30 | ΔRSI 0 (fixed) | ΔRSI > 0 (rising) | ΔRSI ≤ 0 (falling) |
| B1 | breadth > 80 | RS = BT median | RS > median | RS ≤ median |
| B2 | breadth > 80 | alt corr = BT median | ≤ median | > median |
| B3 | breadth > 80 | hours = BT median (NOT the 1.0 h REANCHORED cut — SKYAI sits at 1.00 h) | ≤ median (early) | > median (late) |

All four cells are shown per read (zone × split and outside-zone × split). The theory predicts an INTERACTION: the split matters mainly
inside the zone. Information only: REANCHORED (trigger A ∧ hours > 1.0) × breadth cell counts (backtest has no trigger stamp → hours > 1.0
only, labelled as such).

## Statistics
- Cells: N · WR · avg % · Σ · distinct UTC days (window = UTC day; same-day fills = one observation) · top day / pair share of the loss.
- Window-clustered bootstrap (resample UTC days, 4,000): CI of the theory-bad cell mean and of (bad − good) inside the zone.
- **Family-wise null over the 5 reads:** for each read, stat = bad-cell mean − good-cell mean inside the zone; family stat = the most
  negative of the 5; null = outcomes shuffled within each read's zone (2,000), same min; p = share ≤ observed. Run on pooled real and on backtest.
- Unscored fills (missing variable) are excluded from that read and counted in the coverage table, never counted as "rest".

## Decision rule (frozen)
- The theory-bad cell is judged against the locked expectancy bar: WR < HT breakeven (≈ 40 %) · avg < 0 with P ≥ 0.95 (day bootstrap)
  · ≥ 8 windows · no window / pair ≥ 50 % of the loss · N ≥ 15.
- Real pooled zone N is ≈ 8 (HT_BREADTH) → the real bad cell CANNOT reach N ≥ 15; this is known before results.
- **Ship candidate** only if the bar passes on the backtest AND the real bad cell has avg < 0 AND the family-wise p < 0.05 — then, per the
  OBSERVE-FIRST rule (real cell below the gates), it ships as an OBSERVE line with the frozen cut, with before → after (DCR-cal one size,
  max DD, worst day, master per batch / B28+post / backtest), LOO and a 30–50 % haircut shown.
- If the backtest bar fails but the real and backtest bad cells both lean negative with the predicted interaction → observe-line proposal
  with the frozen cut. Otherwise → refuted (read named), with a re-open trigger.
- SKYAI (12-10 08:55, bear 91.1, BTC RSI 15.6 falling from 34.0, alt corr 0.206, hours 1.00, −4.03) is in-sample: its cell is reported per read.
