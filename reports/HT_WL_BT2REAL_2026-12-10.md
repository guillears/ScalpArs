# WILLY_HT winners vs losers — the 2-year backtest proposes, the real fills decide (2026-12-10, research only)

**Question (operator):** what separates FRENZY_WILLY_HT winners from losers? Search the 2-year HT backtest (negative overall), then check every
candidate against the real fills. **Pre-registration:** reports/HT_WL_BT2REAL_2026-12-10_PREREG.md (written after step 0 and the parity pass,
before any stage-1 result). **Code:** scripts/HT_WL_BT2REAL_2026-12-10.py (`--stage step0 | features | search`). **Data / run log:**
reports/HT_WL_BT2REAL_2026-12-10_data/ (parity.csv, cuts_frozen.csv, stage1_all.csv, shortlist.csv, step0_twins.csv, search_run.txt).
No bot, config or engine change. No network (local 5m store + the HT_BEAR2D 12-10 fetch).

## 0 · Prior-study check
| prior | tested | verdict | new here |
|---|---|---|---|
| HT_TP6_WL 11-18 · HT_FILTER_BT 11-26 · HT good coin 12-01 (253 cells) | real-fill stamps, 1D / 2D, BT cross-check | nothing passes | BT-first search with a 2025 → 2026 holdout before real fills |
| DL 701 audit 12-09 | BT gate parity, live-window gap | BT fair; live-window gap = mixed execution / old config | same-window twins re-run on today's cohorts + quarters |
| HT_BREADTH / HT_BEAR2D 12-10 | breadth, BTC RSI, alt corr, coin RS, hours (1D + 5 2D) | refuted (p 0.16 / 0.30) | all-pairs 2D over 33 variables, both directions |

## 1 · Step 0 — why is real HT ≈ +3.6 %/trade and the backtest ≈ −0.1?
**Backtest (336 crash-kept fills, today's stack and exit) by quarter:** 2025-Q1 11 · −2.03 · Q2 36 · −0.25 · Q3 21 · +0.23 · Q4 52 · +0.96 ·
2026-Q1 30 · −0.34 · Q2 52 · −1.17 · Q3 81 · −0.07 · Q4 (to 11-17) 53 · +0.34. Halves −0.67 / +0.75 / −0.87 / +0.09. All 336 · 39 % · −0.10
(−0.17 without the best 3).
**Real (33 crash-kept):** master 13 · 85 % · +4.56 (8 days) · B28 19 · 74 % · +3.32 (9 days) · post 1 · −4.03 → 33 · 76 % · +3.59 (+3.30 w/o best 3).

**Same window (10-23 → 11-17; the backtest ends 11-17, so B28 + post has no backtest at all):**
| | N | WR | avg % | days |
|---|---|---|---|---|
| backtest, crash-kept, in window | 30 | 47 % | +0.71 | 16 |
| backtest, rest of the 2 years | 306 | 39 % | −0.18 | 230 |
| real master, crash-kept | 13 | 85 % | +4.56 | 8 |
| backtest fills live also took (twin ± 30 min) | 11 | 73 % | +3.39 | 7 |
| backtest fills live never took | 19 | 32 % | −0.85 | 13 |
- **Outcome parity:** 10 of the 13 real fills have a backtest twin; the twins book the same result (real +4.13 vs BT +4.14, same sign 100 %,
  all within 0.5 pt). The 3 real fills without a twin all hit +6. Backtest recall of all 49 real HT fills in the window (raw signals) 38 / 49.
- **Why live skipped 19 backtest fills (DL 701 recount):** 8 an old config (Alpha coins unread before DL 464, removed since — today's bot
  would take them), 10 execution misses (dislocation, open refused, green-bar wait, late join, depth guard, journal gap — 5 W / 5 L), 1 late
  join. None is a gate the live bot applies today.

**Conclusion (step 0):** both, and neither is removable by a rule. (a) **Market:** the live weeks are a good backtest quarter (+0.71 in
window vs −0.18 elsewhere; 2026-Q4 ranks 2nd of 8 quarters) — the backtest swings between −2.0 and +1.0 per quarter. (b) **Trade set:** inside
the window live booked the better 11 of 30 signals (+3.39 vs −0.85 for the 19 it skipped), but the skips are an old config plus mixed
execution misses, not a filter today's live gates apply. So the backtest cannot be restricted to "live-like" fills by any stated rule — the
search runs on the full backtest; market-wide variables are treated as regime candidates (day units). The real +3.6 is mostly a favourable
window plus favourable misses; the honest expectation for today's HT is closer to the backtest's quarter range than to the real mean.

## 2 · Method
- **Label:** 5m path "+6 before −4 within 24 h" (same-bar = loss) agrees with booked net ≥ 5.5 on 99 % (BT, 342) / 98 % (real, 41). Booked
  net % is the ranking outcome (BT priced on the 1m path; real re-priced at today's exit by the B28 machinery). 1m path not re-run here.
- **Stages (pre-registered):** SEARCH = BT 2025 (120 fills · 98 days · +0.20) → HOLDOUT = BT 2026 (216 fills · −0.30) → DECIDE = real 33.
  2,244 cells (33 variables × 4 one-variable zones at terciles / median + 528 pairs × 4 median quadrants). Ranked by a UTC-day-clustered t
  of zone − rest; eligible = zone ≥ 20 fills on ≥ 10 days, rest ≥ 20, same sign in both 2025 halves. Family-wise null: net shuffled over the
  2025 fills, whole search re-run 1,000×, statistic = max |t|. Shortlist ≤ 10 (Jaccard ≤ 0.6 dedupe).

## 3 · Coverage and parity (real fills, rebuilt value vs the bot's stamp)
| class | variables | parity |
|---|---|---|
| P pair | 5m RSI, ADX, ATR %, EMA13–50 gap, dist to EMA13, 24 h volume, last bar return, funding, WILLY dip, WILLY pre-volume | corr 0.993–1.000; funding 0.89 (same side 92 %); dip 0.985 and pre-vol 1.00 on N 6 only |
| P market | BTC vs 24 h high, vs 30 d high, BTC ATR, BTC 1 h RSI, breadth, BTC 5m RSI, RSI change, alt corr | 0.905–1.000 (1 h RSI same side 95 %) |
| R (no same-definition stamp; identical code on identical klines both sets) | coin return 1 h / 4 h / 24 h, dip from 6 h high, hours since 6 h high, pump size (6 h high vs 24 h low), vs 24 h VWAP, last-hour volume, 24 h vol vs 7 d, RS vs BTC, own corr; BTC return 1 h / 4 h / 24 h, breadth change | n/a |
Coverage: BT 331–336 of 336 on every variable; real 33 / 33 on kline variables, 30 on stamp-based ones (3 B28 admitted refusals carry
no stamps), 32 on dip / pre-vol, 30 on funding.
**Blind spots (dropped):** hours since spike (BT rebuild vs real stamp, parity never tested; "hours since 6 h high" stands in) · close
location · spike-anchored VWAP · market cap, vol / mcap, CMC rank, pair age, alpha tag, alt beta (no BT history) · order book, depth, OI,
liquidations (no BT) · the stamped run % (different definition; R `k_run24` used). The 5m BT store for alt corr ends 11-15 (no BT fills after).

## 4 · Stage tables (zone N · WR · avg % · days; Δ = zone − rest)
Stage 1: 2,244 cells → 872 eligible. **Family-wise null p = 0.148** (observed max |t| 4.52, null 95th pct 5.02): the best 2025 cell is
what chance produces in a search this size. Per-cell adjusted p 0.15 … 0.98.
| # | cell (frozen cut; M = market-wide) | dir | BT 2025 (search) | BT 2026 (holdout) | → | real | real same sign |
|---|---|---|---|---|---|---|---|
| 1 | 24 h vol > 2.06 × 7 d ∧ BTC ≤ −7.3 % off 30 d high (M) | block | 24 · 12 % · −2.80 · 23 d (Δ −3.75) | 33 · 36 % · −0.35 (Δ −0.09) | pass | 15 · 73 % · **+3.41** · 11 d (Δ −0.34) | yes |
| 2 | last bar ≤ −0.59 % ∧ coin 24 h ≤ +18.5 % | block | 26 · 15 % · −2.52 | 49 · 45 % · +0.49 (Δ +0.99) | drop | 8 · +3.67 | no |
| 3 | 24 h vol ≤ 2.06 × 7 d ∧ breadth > 36 (M) | keep | 31 · 65 % · +2.47 | 75 · 33 % · −0.71 (Δ −0.68) | drop | 6 · +2.65 | no |
| 4 | pump ≤ 30.7 % ∧ 24 h vol > 2.06 × 7 d | block | 21 · 19 % · −2.38 · 21 d | **19 · 21 % · −1.96 · 18 d (Δ −1.85)** | pass | 3 · 67 % · +2.63 · 3 d | yes (Δ −1.06) |
| 5 | last bar > −0.59 % ∧ BTC 1 h > 0 (M) | keep | 27 · 67 % · +2.64 | 52 · 44 % · +0.44 (Δ +0.93) | pass | 8 · +3.47 (Δ −0.15) | no |
| 6 | BTC ≤ −7.3 % off 30 d high ∧ BTC 4 h > +0.20 % (M) | block | 28 · 21 % · −1.85 | 22 · 32 % · −0.87 (Δ −0.67) | pass | 12 · 75 % · **+3.45** · 8 d | yes |
| 7 | pump ≤ 30.7 % ∧ BTC 1 h RSI > 51 (M) | block | 22 · 18 % · −2.18 | 35 · 29 % · −1.17 (Δ −1.08) | pass | 2 · +6.00 | no |
| 8 | ADX > 36.8 ∧ pump ≤ 30.7 % | block | 29 · 24 % · −1.69 | 36 · 44 % · +0.42 (Δ +0.83) | drop | 3 · −0.71 | yes |
| 9 | ADX ≤ 36.8 ∧ BTC 4 h ≤ +0.20 % (M) | keep | 31 · 61 % · +2.11 | 78 · 41 % · +0.10 (Δ +0.59) | pass | **14 · 93 % · +5.28 · 11 d** (Δ +2.94) | yes |
| 10 | 24 h vol ≤ 2.06 × 7 d ∧ BTC 24 h ≤ +0.35 % (M) | keep | 31 · 61 % · +2.15 | 75 · 41 % · +0.09 | pass | 13 · +2.87 (Δ −1.19) | no |
Funnel: 2,244 → 872 eligible → 10 shortlisted → 7 holdout same sign (chance level for 10 cells: P(≥ 7) ≈ 0.17) → 4 real same sign (#1, #4,
#6, #9) → 1 with real N ≥ 15 on ≥ 8 days (#1). The shrink from search to holdout (e.g. #1 Δ −3.75 → −0.09) is the usual winner's-curse decay.

## 5 · Survivors (holdout ∧ real same sign) — bars and before → after at one size (DCR %/day · max DD % · worst day %)
| cell | source | zone | bar | DCR before → after (block the zone) |
|---|---|---|---|---|
| #1 block | BT 2026 | 33 · 36 % · −0.35 · P(< 0) 0.65 | fail (confidence) | −0.236 → −0.187 · DD −70 → −63 |
| | master | 6 · 83 % · +4.55 | **zone wins** | +2.02 → +1.08 |
| | B28 + post | 9 · 67 % · +2.64 | **zone wins** | +2.22 → +1.33 · DD −3.7 → −4.1 |
| #4 block | BT 2026 | 19 · 21 % · −1.96 · CI −4.06 … +0.23 · P(< 0) 0.97 · 18 d · top day 7 % / pair 7 % · LOO −2.40 … −1.84 | **BT passes** | −0.236 → −0.128 · DD −70 → −61 |
| | master | 0 | — | unchanged |
| | B28 + post | 3 · 67 % · +2.63 | real too thin, zone wins | +2.22 → +1.91 |
| #6 block | BT 2026 | 22 · 32 % · −0.87 · P(< 0) 0.81 | fail (confidence) | −0.236 → −0.171 |
| | master / B28 + post | 2 · +6.03 / 10 · 70 % · +2.94 | **zone wins** | +2.02 → +1.61 / +2.22 → +1.09 |
| #9 keep | BT 2026 | 78 · 41 % · +0.10 | Pattern-W fail (WR 41 %) | — |
| | real | 14 · 93 % · +5.28 · 11 d (master 6 · +6.01, B28 + post 8 · +4.74) | Pattern-W fail (N < 30) | — |
Three of the four survivors are block cells whose real zone is clearly profitable (+2.6 … +3.5 %/trade): blocking them would cut the real
DCR by 0.3–1.1 %/day — never block a winning cohort. #4 is the only cell that passes the locked bar on unseen backtest data (2026), with a
30–50 % haircut its Δ is ≈ −0.9 … −1.3 pt; on real fills it is 3 trades, 2 winners. #9 is a keep cell that is strong on real fills but flat
(+0.10) on the 2026 backtest and far from Pattern-W shape.

## 6 · Meaning
- The backtest does not contain a separator stronger than chance: the family-wise null is 0.148, and the 2025 → 2026 decay is large.
- The cells that hold out in the backtest point the same way the live record contradicts: the backtest says HT loses when BTC is deep below
  its 30 d high and bouncing (#1, #6), the real fills (Oct–Dec, BTC 25 % below its 30 d high on most days) won there at +3.4. That is the
  regime caveat from step 0: the live weeks are a different market slice from most of the backtest.
- The one mechanism-shaped cell is #4 — **small pump (6 h high ≤ 31 % above the 24 h low) with 24 h volume > 2 × its 7-day norm**: heavy
  volume without much price progress reads as supply absorbing the spike, so a dip buy has nobody to sell to. It holds in both backtest
  years (21 % WR in each). Real evidence: 3 fills. It is not a ship and, under the frozen rule (family p ≥ 0.10), not an observe line either.

## 7 · Verdict
**CLOSED — no ship, no observe line.** Family-wise p 0.148 (> 0.10), no cell passes all three stages plus the bar, and every block cell
that survives to the real fills is profitable there. Frozen re-open triggers (cuts from reports/HT_WL_BT2REAL_2026-12-10_data/cuts_frozen.csv,
read by hand at batch reviews, no scout): **#4** `k_run24 ≤ 30.72 ∧ k_qv24_vs7d > 2.064` on ≥ 15 forward fills / ≥ 8 days averaging < 0 ·
**#9** `k_adx ≤ 36.81 ∧ BTC 4 h ≤ +0.20 %` (day units) on ≥ 30 forward fills with WR ≥ 70 %.
**Caveats:** real N is 33 (B28 + post has no backtest twin period); the 1m path was not re-run (label agreement 98–99 %); R-class variables
have no stamp to check against; the null shuffles single fills, not whole days (the ranking t is day-clustered, so the effect on p should be small but it is not measured).
