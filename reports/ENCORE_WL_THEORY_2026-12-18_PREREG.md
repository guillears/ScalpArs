# ENCORE — winners vs losers, theory first, under TODAY's exit — PRE-REGISTRATION

Frozen 2026-12-18, written BEFORE any entry variable below was computed or joined to an outcome. Looked at before writing: only the cohort sizes and the era averages of today's exit (already published in DL 695 / 776: 2025–26 106 · +12.27, 2021–24 45 · +6.69 with the crash guard).

## Operator ask
"no winners vs losers analysis for encore in backtest, putting theory first of what's the trade about".

## Prior-study check (cite, not re-run)
| Tested | DL | Exit era | Verdict | What is NEW here |
|---|---|---|---|---|
| Blind W/L screen, 9,855 zones × REACH / WORKED / WIN, frozen on 2025–26, confirmed on 2021–24 (reports/ENCORE_WL_2026-12-01_frozen.json) | 681 | OLD (trail 20 % / 5 × ATR, no fade) | nothing beyond CHURN (best p 0.52) | theory first, ≤ 13 variables with directions fixed in advance (no zone search) |
| 253 cells "good HT coin" | 677 | HT +6 | 0 pass; $130M floor | — |
| CHURN skip (taker ≤ 50.3 % ∧ vol24/7d > 1.613) | 677 | OLD | shipped as the entry skip | already removed from the cohort |
| $130M floor grid | 680 | 5 × ATR | keep $130M | — |
| Exit studies (locks, fade arm, TP, spike limits, k, squeeze exit) | 681 / 689 / 776 / 777 | today | all fail | outcomes here are TODAY's exit (−10 net stop · 5 × ATR(1h) trail · buyers-fade @+30 · 120 h) |
| MARKET_CRASH guard on ENCORE | 693 / 695 | today | 7 re-buys blocked | cohort here is AFTER the guard |
Re-open trigger of DL 681: none formal; this is a new hypothesis-driven read on a new exit era, so it is not a pure repeat. NEW also: the right-tail label (GIANT) and the spot share (never stamped on ENCORE before).

## Cohort (fixed)
The DL 776 / 777 walk set (scripts/ENCORE_EXIT_SEARCH_2026-12-18.py `build()`, parity vs enc_walk FADE 0.0000 required): ≥ $130M · UP10 trigger · R ≥ 1 · CHURN skip · **MARKET_CRASH rows removed (enc_walk `crash`) BEFORE** the one-position-per-coin pass on today's exit. Expected N: 2025–26 106 · 2021–24 45. Eras: 2025 / 2026 (by entry year, 2025–26 rows) and 2021–24 (nm == OOS).

## STEP 1 — Theory (what the trade is)
ENCORE buys a coin that HT already bought on a spike and sold at +6, once it closes ≥ +10 % over HT's entry within 24 h. It is a **second-leg continuation bet**: the coin has already shown one burst, and the re-acceleration tells us someone is still buying. Its money is the right tail: 2025–26 w/o best 3 ≈ half the average; four trades (BR, FHE, POWER, AKE) carry most of it.

Two stories compete for the same +10 % close:
- **GIANT = genuine new demand.** A wider buyer base arrives (spot buyers, new longs opening positions), so open interest RISES with price, taker buying stays positive hour after hour (not one minute), volume is spread over the day, the coin is not yet stretched far above its own average price, funding is not yet crowded, and BTC is not falling (alts need a calm or rising tide).
- **LOSER = a squeeze-driven burst.** Shorts are forced out (OI FALLS while price rises), the move is one or two violent bars, the buyers are perp-only, longs are already crowded (high funding), the entry sits far above VWAP / the last hour has gone vertical, and the market is weak — so when the forced buying ends, price falls back through our −10 stop.

## Variables (13, five families; every one known at the entry bar's OPEN = uses only bars / snapshots that closed before `ent_t`)
| # | family | variable | definition (no look-ahead) | predicted GOOD side | cut (fixed now) |
|---|---|---|---|---|---|
| 1 | F1 who buys | `spot_share24` | spot USDT 24 h quote volume ÷ perp 24 h quote volume, the 24 full hours before the entry hour (data.binance.vision spot 1h; no spot market listed then = 0) | higher | median 2025–26 |
| 2 | F1 | `taker24h` | perp taker-buy share of quote volume, last 1,440 closed 1m bars | higher | median 2025–26 |
| 3 | F1 | `taker_red` | taker-buy share on the DOWN 5m bars of the last 4 h (buyers absorb dips) | higher | median 2025–26 |
| 4 | F2 positioning | `oi_4h` | % change of sum_open_interest, snapshot ≤ entry − 5 min vs 4 h before (5m metrics archive) | > 0 (OI rising) | 0 (round) |
| 5 | F2 | `oi_vs_px24` | OI 24 h % change − price 24 h % change (OI keeping pace with price) | higher | median 2025–26 |
| 6 | F2 | `funding` | last SETTLED funding rate before entry, % | ≤ 0.01 (not crowded) | 0.01 % (exchange base rate) |
| 7 | F3 volume persistence | `vol_conc24` | largest 1h quote volume of the last 24 h ÷ the 24 h total | lower (spread) | median 2025–26 |
| 8 | F3 | `buyhrs12` | count of the last 12 full hours with net taker buying > 0 | higher | median 2025–26 |
| 9 | F3 | `vol24_7d` | 24 h quote volume ÷ the 7-day daily average (attention) | higher | median 2025–26 |
| 10 | F4 extension | `vs_vwap24` | last close vs 24 h VWAP, % | lower | median 2025–26 |
| 11 | F4 | `ret60` | last 60 min return, % (vertical burst into the entry) | lower | median 2025–26 |
| 12 | F5 market | `btc24` | BTC 24 h return to the last closed 1h bar, % | > 0 | 0 (round) |
| 13 | F5 | `btc_reg` | BTC daily EMA50 ÷ EMA200 − 1 on days closed before the entry day, % | > 0 (bull) | 0 (round) |
Medians are taken from the 2025–26 cohort's feature values only (outcome-free) and written to the cuts file before the evaluation step runs. Unscored rows (NaN) are left out of that variable's read, and the coverage is reported.

Ambiguity stated up front: `funding` ≤ 0.01 also contains NEGATIVE funding (shorts crowded = squeeze fuel), which the squeeze story calls a loser. The direction is fixed as above; the opposing reading is a known risk.

**Blind spots (cannot compute at entry for the backtest):** order-book depth / refill · liquidation feed · alt breadth (share of alts up) · spot-vs-perp lead (which venue moved first, needs spot 1m) · social / news attention · true market cap / float unlock. Spot share = 0 is exact for "no spot pair" only if data.binance.vision has the spot files (a missing file is read as no spot; symbol tried as-is, then with the 1000 / 1000000 / 1M prefix removed).

## STEP 2 — Labels (fixed)
GIANT = today's net ≥ +30 % · WIN = net > 0 · REACH = best price gain while held (the walk's `peak_held`). Descriptive anatomy first: winners vs losers vs giants by hold hours, REACH, exit type (stop / trail / fade = `signal` / time = `end`), share of losers that reached ≥ +10 % first.

## STEP 3 — Tests (fixed)
Per variable, the GOOD side vs the other side: N, WR, avg net, GIANT rate, avg REACH — in 2025, 2026 and 2021–24.
**PASS** needs all of:
1. **Direction:** avg-net gap (good − other) > 0 in 2025, 2026 AND 2021–24; a side with < 5 fills in an era = that era fails.
2. **Tail-robust:** gap > 0 after removing the era's best 3 trades, in 2025–26 AND 2021–24.
3. **Family-wise null:** one-sided max-null p ≤ 0.10 on 2021–24 (out of sample in outcomes for this hypothesis): statistic = Welch t of the gap on net clipped at +100; null = outcomes permuted by DAY BLOCKS (whole days shuffled, rows re-dealt), max t over all 13 variables, 4,000 draws. The same null on 2025–26 is shown as information (2025–26 outcomes were already searched by DL 681).
4. **Keeps the tail:** the good side holds ≥ 60 % of the GIANTs, in each era with ≥ 3 giants (else both eras pooled).
A 2D read only for pairs whose both members passed in 1D. Real ENCORE fills (exports_archive/scalpars_orders_paper_2026-12-18_12-18-45.csv, `cell_multiplier_source == ENCORE_LONG`, 5 fills) shown per PASSING variable as information only (none passing → not computed).

## STEP 4 — Verdict
PASS → an OBSERVE line candidate (the operator decides; never armed from this). Else NOTHING, no change. Haircut 30–50 % on any gap quoted for 2025–26.

Files: scripts/ENCORE_WL_THEORY_2026-12-18.py (steps `feat` → cuts file → `eval`) · reports/ENCORE_WL_THEORY_2026-12-18.md · caches reports/ENCORE_WL_THEORY_2026-12-18_data/.

## ADDENDUM 1 — BTC daily regime × every variable (operator "what about 2D?"; written 2026-12-18 BEFORE any variable or regime × variable result was computed)
- **BTC_BULL** = BTCUSDT futures 1d EMA50 > EMA200 (ewm span 50 / 200, adjust=False) on the last CLOSED daily candle before the entry day. (= variable 13 `btc_reg` > 0; the coordinator's 1D read: giants ≥ +30 split 13 bull / 12 bear, no separation.)
- **2D:** BTC_BULL × EVERY one of the other 12 variables (not only 1D passers), each at its pre-fixed cut → 4 quadrants (bull·good, bull·other, bear·good, bear·other): N, WR, avg net, GIANT count / rate per era (2025, 2026, 2021–24).
- **Candidate = a regime-conditional rule:** "inside regime r, keep the variable's GOOD side" → 24 candidates (12 variables × 2 regimes). Statistic = Welch t of the gap (good − other) inside the regime on net clipped at +100.
- **Luck control:** max t over all 24 candidates vs the same max on outcomes shuffled WITHIN era (rows re-dealt, regime and variable values fixed), 2,000 shuffles; p on 2021–24 (decides) and 2025–26 (information). **Window-units caveat:** BTC regime runs in long blocks → the number of distinct regime stretches (runs of consecutive days with the same BTC_BULL value) that contain the fills is counted and shown per era and regime; evidence is in stretch units, not trades.
- **PASS** = the 1D rules applied inside the regime (gap > 0 in 2025, 2026 AND 2021–24 with ≥ 5 fills per side, else that era fails · gap > 0 without the era's best 3 in 2025–26 AND 2021–24 · family p ≤ 0.10 on 2021–24 · the good side keeps ≥ 60 % of the regime's giants, per era with ≥ 3 giants in that regime, else pooled) AND the good side and the other side EACH draw their fills from ≥ 2 distinct regime stretches in every era.
- Reported as its own section.
