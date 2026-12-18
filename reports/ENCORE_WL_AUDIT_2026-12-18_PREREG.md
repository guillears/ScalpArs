# ENCORE W/L — ADVERSARIAL AUDIT of the 12-18 null — PRE-REGISTRATION (addenda to ENCORE_WL_THEORY_2026-12-18_PREREG.md)

Frozen 2026-12-18, written BEFORE any number in this file's sections A–F was computed.
**Disclosure (what was already seen when this was written):** the full theory-study report (reports/ENCORE_WL_THEORY_2026-12-18.md): its 1D / BTC-regime 2D tables, the verdict NOTHING, and the reversed signs in 2026 of spot listing (no-spot +35.2 vs spot +1.5), funding (≤ 0.01 side lower) and vol_conc24 (concentrated side +49.1). Nothing about coin age, distance to highs, prior pumps, 30-day range position, entry hour, the 1m path after entry, or any 2D pair other than BTC regime × variable has been looked at. The spot-related test in D is therefore NOT independent evidence; it is re-read only through the transferable proxy (coin age) and the overlap table.

## Operator ask
"18 vs 88 and nothing separates winners vs losers? hard to believe! act and question results as the best quant in the world".

## Prior-study check
| Tested | DL | Exit era | Verdict | NEW here |
|---|---|---|---|---|
| Blind 9,855-zone W/L screen (REACH / WORKED / WIN) | 681 | old (pre-fade) | nothing beyond CHURN | power, giant-rate statistic, rank statistic, exhaustive 2D on today's exit |
| 13 theory variables 1D + BTC regime × variable | WL_THEORY 12-18 (not yet in DL) | today | nothing | this audit |
| 13 in-trade exhaustion signals incl. `stale6_taker` (no new high for 6 h ∧ taker < 50 %), armed at +0 / 30 / 100 | 677 | pre-fade | only cvd_div@30 (armed DL 689) | a pure CLOCK + P&L no-progress exit (no taker leg, armed from the entry) was never tested on ENCORE |
| Profit locks / fade arm / trail k / TP / spike limits / BTC shock / squeeze exit / trail cap | 681, 689, 776, 777, TRAIL_CAP | today | all fail | E's time-stop is a LOSS-side exit; every earlier cell acted on the profit side |
| HT_CONT 26 exits incl. a 24 h hold (HT encore design) | 668 | n/a | design input | — |
Re-open: none of DL 681 / 777's formal triggers fired; the operator's explicit challenge is the trigger. Not a pure repeat (new statistics, 2D scope, new data).

## Cohort (unchanged)
The theory study's 151 rows (reports/ENCORE_WL_THEORY_2026-12-18_data/eval_rows.pkl: 2025 62 · 2026 44 · 2021–24 45), today's exit, after the MARKET_CRASH guard, one per coin. GIANT = TODAY net ≥ +30. Variables / directions / cuts of the 13 = cuts.json (frozen 12-18 12:51). Per-pair note: 2021–24 has 19 distinct coins for 45 fills — concentration reported.

## A. POWER (no outcome-dependent choices)
- **Giant-rate test:** per era with the actual N and the actual giant count, split into two halves (the median split the 13 use), simulate 4,000 data sets where the good side's giant rate = r × the other side's (total giants per era kept at the observed rate in expectation), r ∈ {1.5, 2, 3, 4, 6}; power of one-sided Fisher at α 0.05 (single test) and at the family level (α = 0.10 / 13 Bonferroni ≈ 0.0077, a conservative stand-in for the max-null).
- **Original statistic (Welch t on net clipped at +100):** simulated data sets built the same way (giants drawn from the era's giant nets, non-giants from the era's non-giant nets, both pools fixed), power of t ≥ the 90th percentile of the ORIGINAL 2021–24 family max-null (recomputed with the original day-block null on the 13 real variables) — i.e. the power of the decisive leg as it was run — and power of the full 3-era direction leg.
- **Min detectable avg-net gap at 80 %:** normal approx, (z_α + z_0.8) × sd(clipped net) × √(1/n₁ + 1/n₂), α one-sided 0.05 and 0.0077, per era.
- Stated plainly: could the first test see a 2× giant rate? (yes iff power ≥ 80 % at r = 2 on the deciding era).

## B. RIGHT STATISTIC (same 13, same cuts, same directions)
- (i) **GIANT rate:** good-side giant rate vs other side; statistic = pooled two-proportion z (one-sided per theory direction); family max-null over 13 by 4,000 day-block permutations of outcomes within era (the original `day_block_perm`). Fisher one-sided p shown per variable per era (information).
- (ii) **Rank:** Mann-Whitney U on net capped at +100, standardised z (tie-corrected normal), one-sided; same family max-null.
- **PASS (each statistic separately):** direction right in 2025, 2026 AND 2021–24 (≥ 5 fills per side; for (i) a giant-rate tie counts as wrong) ∧ family p ≤ 0.10 on 2021–24 ∧ good side keeps ≥ 60 % of giants (era rule of the theory study). 2025–26 family p shown as information.

## C. EXHAUSTIVE 2D (78 pairs × 4 quadrants = 312 cells, frozen cuts)
- Cell = quadrant (sideA × sideB); compared with the REST of the era. Two statistics: giant-rate z (pooled) and Welch t on net clipped at +100. Signed: positive = the cell is better (a "keep only this cell" rule), negative = the cell is worse (a "skip this cell" rule) → two-sided max |stat|.
- A cell needs ≥ 8 fills in 2025–26 (else not scored).
- **Discovery on 2025–26:** max |stat| over all scored cells (each statistic its own family) vs 1,000 shuffles of outcomes WITHIN year (2025 and 2026 separately; features fixed). Family p per cell = share of shuffles whose max ≥ the cell's |stat|.
- **Top 10 per statistic** (by |stat| on 2025–26) → **confirmed ONCE on 2021–24**: same cell definition, same sign required, one-sided per-cell permutation p (4,000 within-era shuffles) and a max-null over the 10 (p_OOS-family). Per-year direction (2025, 2026) shown.
- **PASS** = 2025–26 family p ≤ 0.10 ∧ same sign in 2025, 2026 and 2021–24 (≥ 5 fills in the cell and ≥ 5 in the rest in each) ∧ 2021–24 top-10 family p ≤ 0.10 ∧ (a keep-cell rule keeps ≥ 60 % of giants; a skip-cell rule removes ≤ 40 % of giants). PASS → observe candidate only.

## D. NEW THEORY VARIABLES (direction + cut fixed here; computed from data.binance.vision USDT-M futures 1d monthly klines (no fapi weight) and the cached 1m bars; no outcome joined before cuts.json-audit is written)
Theory: a giant needs NO overhead supply (nobody trapped higher waiting to sell) and FRESH attention (first discovery, not a repeat pump the market has learned to fade).
| # | variable | definition (no look-ahead) | good side | cut |
|---|---|---|---|---|
| D1 | `age_d` | days from the coin's first futures 1d kline to the entry; listing = first kline after the LAST gap > 60 days in the daily history (a reused symbol = a new coin) | younger | ≤ 90 d |
| D2 | `d_ath` | last 1m close before entry vs the max of all daily highs of days CLOSED before the entry day and the 1m highs of the entry day before entry, % (≤ 0) | nearer the high | ≥ −10 % |
| D2b | `d_90` | same with the 90 days before the entry day | nearer | ≥ −10 % |
| D3 | `pumps30` | count of days in the 30 CLOSED days ending 3 days before the entry day (excludes the current HT / ENCORE episode) with daily high ≥ 1.30 × daily open | fewer (first pump) | = 0 |
| D4 | `rpos30` | (last close − 30-day low) ÷ (30-day high − 30-day low), the 30 days up to the entry (closed days + the entry day's 1m before entry) | higher (breakout) | ≥ 0.80 |
| D5 | `hour` | entry hour UTC, 4 blocks of 6 h | information only | — |
- **Outcome-free fallback:** if a side of a D variable has < 10 fills in 2025–26 at the round cut, the cut becomes the 2025–26 median (written before outcomes).
- **Lag check:** every daily bar used closed before the entry day; the entry day's part uses 1m bars < ent_t. Listing date is public at entry.
- **Tests:** the theory-study rule (avg-net gap > 0 in 2025, 2026, 2021–24 with ≥ 5 per side ∧ > 0 without the era's best 3 in 2025–26 and 2021–24 ∧ one-sided family max-null p ≤ 0.10 on 2021–24 over the 5 D1–D4 variables, Welch t on net clipped +100, 4,000 day-block draws ∧ keeps ≥ 60 % of giants) AND the B (i) giant-rate statistic on the same 5 (same pass legs). Either PASS → observe candidate.
- **Spot × age overlap:** 2×2 per era (spot listed yes/no × age ≤ 90 d yes/no): N, avg net, giants. Information; the spot read is NOT a test here (already seen).

## E. POST-ENTRY EARLY SEPARATION (exit lever)
- Each fill's own 1m path (the walk's grid, entry o × 1.001, exit × 0.999, 0.05 % per side). Checkpoints t = 30 min, 1 h, 2 h, 4 h: mark-to-market net at the close of the bar ending at t (funding ignored in the mark; trades already closed by today's exit at t use their booked net and are labelled closed). Tables per era: P(giant | open ∧ net_t ≤ 0), P(giant | open ∧ net_t > X) for X ∈ {0, 5, 10}, N each; open-interest % change entry → t (5m metrics archive, snapshot ≤ the time) for giants vs losers (information).
- **Exit family (frozen, 4 cells, on top of today's exit):** at the close of the bar ending t after the entry minute, if the trade is still open and its net (same booking, incl. funding so far) ≤ thr → sell at the next 1m open. (t, thr) ∈ {(1 h, 0), (2 h, 0), (2 h, −3), (4 h, 0)} → cells T1_0, T2_0, T2_m3, T4_0. The walk is the ENCORE_EXIT_SEARCH `walk()` line logic copied with the extra signal; **parity TODAY vs walk.pkl 0.0000 required**.
- **PASS (DL 776 / 777 rule):** paired Δ (cell − today, winsorised ± 100, on today's one-per-coin set) > 0 in 2025, 2026 and 2021–24 ∧ > 0 without the best 3 Δ in 2025–26 and 2021–24 ∧ 2021–24 day-bootstrap STUDENTISED max-null p ≤ 0.10 over the 4 cells (4,000) ∧ today's giants (≥ +30) still ≥ +30 under the cell ≥ 90 % in 2025–26 and in 2021–24. Each cell's own one-per-coin set, %/day and max DD (SE.path) shown as information. PASS → observe candidate only.

## F. CROSS-VALIDATED MODEL (sanity check)
- Features: the 13 + D1–D4 (age as log1p days); standardised with the 2025–26 mean / sd; missing → 0 after standardising.
- Models: L2 logistic regression (λ = 1, numpy IRLS) and a depth-2 tree (Gini, ≥ 8 fills per leaf), target GIANT.
- **Era-blocked:** fit on 2025–26 → score 2021–24: AUC; 95 % CI by 2,000 bootstrap resamples of 2021–24 rows; permutation p (2,000 label shuffles of 2021–24). Also fit 2025 → score 2026 (information). AUC CI including 0.5 = stated as no out-of-sample skill.

## Verdict
Any PASS → OBSERVE candidate for the operator (never armed from this). Else NOTHING — each null stated WITH its power from A. 30–50 % haircut on any 2025–26 gap quoted.

Files: scripts/ENCORE_WL_AUDIT_2026-12-18.py · reports/ENCORE_WL_AUDIT_2026-12-18.md · cache reports/ENCORE_WL_AUDIT_2026-12-18_data/.
