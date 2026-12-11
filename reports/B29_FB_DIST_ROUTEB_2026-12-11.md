# B29 — FLATBASE_SHORT + DISTRIBUTION_SHORT: order flow at entry (Route B) + scouts on today's stack (2026-12-11)

Research only. No bot, filter, exit, size or config change. Reproduce: `venv/bin/python -I scripts/B29_FB_DIST_ROUTEB_2026-12-11.py`
(all numbers: `reports/B29_FB_DIST_ROUTEB_2026-12-11_data/tables.txt`; per-fill features `features.csv`; screens `screen_*.csv`,
`screens_summary.csv`, `tests_prereg.csv`; scout outputs as printed today `scouts_printed/`). Pre-registration, written before any
Route B value was joined to an outcome: `reports/B29_FB_DIST_ROUTEB_2026-12-11_PREREG.md`.
Operator (12-11): "deep dive again in Flatbase and Dist, use scout, Route B, theory first! understand what divides winners vs losers;
for Flatbase consider master batch trades too (with current filters, sizing and TP levels)".

## 0 · Sample

- New exports `scalpars_orders_paper_2026-12-11_14-12-49.csv` / `scalpars_decisions_paper_2026-12-11_14-24-19.csv` are in exports_archive/.
  They hold **no** FB or DIST fill newer than the cohorts (last FB = UMA 12-11 00:00, last DIST = WOO 12-10 18:15), and none is open.
- Cohorts are re-used, not rebuilt, from this morning's two studies:
  - **FB 40** = master 20 (B24–B27; 17 modelled confirm entries + 3 re-admitted HH) + batch 20 (11-18 → 12-11), on today's stack: net TP +5, price stop +10, one size 0.2 (X = 0.24375).
  - **DIST 17** = the kept fills on today's DIST stack (no master before B28), X = 0.609.
- Reproduced: FB master B25 DCR +0.898 %/day, batch −0.159 %/day. DIST 17 · 35 % · −0.02 %/fill, −0.078 %/day.

## 1 · Prior-study check

| topic | already tested (DL · date · verdict) | new here |
|---|---|---|
| Route B first look at DIST entries | 602 · 11-20 · N = 2 (CYBER W, KERNEL L), nothing separates | all 16 recorded DIST fills |
| DIST "squeeze fuel" (funding, premium, top-trader pos, OI) | 627 · 11-22 · backtest, not supported, leans the other way; the Route B read was not run | the Route B read itself |
| Red candle × OI falling (2D family) | 639 · 11-24 · no survivor | OI on real fills, any window |
| FB crash × crowding (OI 4 h / 24 h, backtest) | 652 · 11-27 · no survivor | OI 60 min before the real fill |
| Route B report: FB losers "drift, no squeeze", OI mixed (descriptive) | 658 / 704 · 11-28 / 12-10 | a pre-registered W/L test with a null |
| Route B order-flow EXIT (peak study) | 626 / 716 · retired | not repeated (this is the entry side) |
| FB / DIST entry W/L on every stamp, quick TP | B29_FB_WL / B29_DIST_WL · today · nothing | not repeated; Route B and the stamps are crossed in 2D |

No re-open trigger had fired. **Genuinely new:** Route B taker flow, book, liquidations, mark / basis, recorder OI and positioning at FB entries (never tested), and at DIST entries on all recorded fills. Also new: the kline taker-volume and REST-OI proxies that reach the FB master.

## 2 · Theory (frozen before computing; full table in the PREREG)

**FB** (the base gives way). A real break should show taker selling (F1), volume (F2), new shorts / OI up (F3), long liquidations (F4), no bid absorbing at the base (F5), non-negative funding (F6), top traders still long (F7) and a premium (F8).

**DIST** (the pump is being sold). The prediction is sell-heavy taker flow (D1), OI flat or falling (D2), no squeeze set (OI up ∧ funding < 0) (D3), no short liquidations (D4), long liquidations (D5), no bid absorbing (D6), funding ≥ 0 (D7) and volume (D8).

Windows are [entry − 5 / 15 / 60 min, entry), and cuts are fixed (0.5, 1.0, 0). The targets are, in order: the path ENTRY label, REACH, then booked W.

## 3 · Coverage (fills scored / fills in the block)

| variable | FB master | FB batch | DIST |
|---|---|---|---|
| after the recorder start (11-19 23:23 UTC) | **0 / 20** | 17 / 20 | 16 / 17 |
| taker flow, book (imb, spread, depth), surge | 0 / 20 | 17 / 20 | 15 / 17 |
| liquidations, funding, basis | 0 / 20 | 17 / 20 | 16 / 17 |
| recorder OI 15 min / 60 min | 0 / 20 | 16 / 20 | 13 / 17 · 10 / 17 |
| top-trader / global L/S, taker B/S ratio | 0 / 20 | 16 / 20 | 14 / 17 |
| REST OI 60 min (≤ 30 days back, +10 min lag) | 4 / 20 (B26–B27) | 20 / 20 | 17 / 17 |
| **kline taker-buy volume (sell share, surge)** | **20 / 20** | 20 / 20 | 17 / 17 |

- **The FB master is not covered by Route B (0 of 20).** The kline proxy is exact: Spearman 1.00 for sell share and 0.99 for surge against Route B on the 32 fills that have both. So F1 / F2 reach all 40 fills.
- REST OI tracks the recorder OI (Spearman 0.92), but differs by a median 1.1 points. That matters for a cut at 0 (§6).
- Stamped proxies for the FB master:
  - `entry_funding_rate` stands in for F6 (tested this morning, null).
  - `entry_pair_volume_ratio` / `global_volume_ratio` stand in for F2.
  - `entry_book_usd_*` are depth, not imbalance, and are batch only.
  - FB has **no OI, liquidation, basis or L/S stamp** (`entry_exh_oi_*` and `entry_dist_pos_*` belong to other sleeves).
- **The ENTRY label cannot be screened:** only 2 FB and 3 DIST NEVER fills are covered (< 5). REACH is the exit-independent target, and booked W comes second.

## 4 · Pre-registered tests (good side − bad side; Δ REACH rank / Δ W; one-sided p in the predicted direction · Holm · two-sided p)

**FLATBASE** (batch 17 on Route B; F1·k / F2·k = kline proxy on all 40; master rows shown where scored):

| test | N (good) | WR good / bad | avg % good / bad | Δ REACH (p · Holm · 2-sided) | Δ W (p · Holm · 2-sided) | reads |
|---|---|---|---|---|---|---|
| F1 sell share > 0.5 | 17 (6) | 50 % / 73 % | −2.86 / +0.34 | −0.17 (0.84 · 1.00 · 0.34) | −0.23 (0.92 · 1.00 · 0.60) | wrong way |
| F1·k pooled 40 | 40 (14) | 71 / 85 | +0.52 / +2.41 | −0.00 (0.51) | −0.13 (0.91) | wrong way; master 86 / 100 |
| F2 surge > 1 | 17 (4) | 50 / 69 | −2.69 / −0.21 | −0.22 (0.88 · 1.00 · 0.26) | −0.19 (0.90) | wrong way |
| F2·k pooled 40 | 40 (10) | 80 / 80 | +1.89 / +1.71 | −0.04 (0.65) | +0.00 (0.70) | flat |
| F3 OI 60 min up (recorder) | 16 (2) | 0 / 79 | −10.8 / +1.43 | −0.38 (0.95 · 1.00 · 0.14) | −0.79 (1.00 · 1.00 · 0.09) | **reversed** (§6) |
| F3 OI up (REST, 24) | 24 (10) | 50 / 79 | −3.11 / +1.57 | −0.20 (0.94 · 1.00 · 0.14) | −0.29 (0.97 · 1.00 · 0.21) | reversed; master 2 / 2 W |
| F4 long liqs > 0 | 17 (16) | — | — | not testable | — | degenerate (16 / 17) |
| **F5 book ask-heavy (imb ≤ 0)** | 17 (9) | **78 / 50** | **+1.31 / −3.16** | **+0.24 (0.08 · 0.76 · 0.15)** | +0.28 (0.25 · 1.00 · 0.33) | predicted way, not significant |
| F6 funding ≥ 0 | 17 (5) | 80 / 58 | +1.92 / −1.92 | +0.07 (0.36) | +0.22 (0.38) | predicted way, weak |
| F7 top-trader L/S > 1 | 16 (13) | 62 / 100 | −1.27 / +4.94 | −0.28 (0.91) | −0.38 (1.00) | wrong way (3 vs 13) |
| F8 premium > 0 | 17 (2) | 100 / 60 | +4.96 / −1.56 | +0.03 (0.50) | +0.40 (0.40) | N 2 |

**DISTRIBUTION** (16 recorded; D1·k / D8·k = kline proxy on 17):

| test | N (good) | WR good / bad | avg % good / bad | Δ REACH (p · Holm) | Δ W (p · Holm) | reads |
|---|---|---|---|---|---|---|
| D1 sell share > 0.5 | 15 (14) | 36 / 0 | +0.06 / −6.23 | not testable | — | degenerate: every DIST entry is sell-heavy (median 0.517) |
| D1·k | 17 (15) | 40 / 0 | +0.69 / −5.32 | +0.07 (0.41 · 1.00) | +0.40 (0.41 · 1.00) | 2 vs 15 |
| D2 OI 60 min ≤ 0 | 17 (1) | 0 / 38 | — | not testable | — | degenerate: 16 / 17 OI UP (median +27 % in 60 min) |
| D3 not squeeze set (OI up ∧ funding < 0) | 16 (3) | 33 / 38 | −0.01 / +0.32 | −0.16 (0.79 · 1.00 · 0.44) | −0.05 (0.79) | the squeeze set is the NORM (13 / 16), no split |
| D4 no short liqs | 16 (0) | — | — | not testable | — | every fill had short liquidations in the hour (median $71k) |
| D5 long liqs > 0 | 16 (16) | — | — | not testable | — | every fill had long liquidations too |
| D6 book ask-heavy | 15 (11) | 36 / 25 | +0.26 / −2.09 | +0.12 (0.26 · 1.00) | +0.11 (0.59) | predicted way, weak |
| D7 funding ≥ 0 | 16 (2) | 50 / 36 | +1.97 / +0.01 | +0.02 (0.50) | +0.14 (0.62) | N 2 |
| D8 surge > 1 | 15 (15) | — | — | not testable | — | degenerate: every DIST entry is a volume surge |
| D8·k | 17 (14) | 36 / 33 | +0.13 / −0.70 | +0.17 (0.22 · 1.00) | +0.02 (0.73) | flat |

**No pre-registered test survives Holm.** The best one-sided result is FB F5 (p 0.08, Holm 0.76).

- **FB:** 4 of 9 testable reads point the WRONG way (sell share, surge, OI, top-trader L/S), so the "real break on aggressive flow" theory is not supported. FB losers do not enter on weaker selling.
- **DIST:** the order-flow state at entry is nearly identical on every fill. It is sell-heavy, on a surge, with OI up strongly, negative funding, and liquidations on both sides. Most of the theory variables cannot split the sample, because the trigger already selects that state.

## 5 · Exploratory screens (1D sign / median / terciles + exhaustive 2D median quadrants, Route B × Route B and Route B × every entry_* stamp ≥ 80 %; ≥ 4 in cell and rest; family p = shuffled-label null of the max |Δ|)

| cohort | target | tests 1D / 2D | null 95 % (1D / 2D) | best \|Δ\| 1D / 2D | family p 1D / 2D |
|---|---|---|---|---|---|
| FB batch, recorded (17; 27 flow + 74 stamps) | REACH | 83 / 5,364 | 0.513 / 0.652 | 0.383 / 0.612 | 0.66 / 0.29 |
| | W | 83 / 5,364 | 0.750 / 1.000 | 0.633 / 0.846 | 0.32 / 0.83 |
| FB OI-scored (24; OI × 75 stamps, null within the 24) | REACH | 10 / 290 | 0.367 / 0.532 | 0.173 / 0.404 | 0.84 / 0.66 |
| | W | 10 / 290 | 0.500 / 0.867 | 0.250 / 0.550 | 0.94 / 0.78 |
| DIST, recorded (15; 27 flow + 99 stamps) | REACH | 78 / 6,073 | 0.480 / 0.534 | 0.376 / 0.463 | 0.53 / 0.91 |
| | W | 78 / 6,073 | 0.800 / 1.000 | 0.714 / 0.909 | 0.19 / 0.85 |
| DIST OI-scored (17; OI × 100 stamps) | REACH | 9 / 296 | 0.379 / 0.500 | 0.121 / 0.442 | 0.97 / 0.29 |
| | W | 9 / 296 | 0.545 / 0.846 | 0.227 / 0.846 | 0.99 / 0.26 |

**Nothing beats the null.**

- **Artefact caught:** the first pooled-40 FB screen showed REST-OI × frenzy_hours at family p 0.001 and OI × cmc_rank at 0.036.
  - That null shuffled labels over all 40 fills, but OI scores only 24, and 16 of the 40 are unscored master winners.
  - Re-run with the null restricted to the 24 scored fills: p 0.66 / 0.78. It is withdrawn and is not a finding.

## 6 · The one lean worth naming: FB OI rising into the entry (exploratory, sign REVERSED vs the pre-registration)

| OI 60 min before entry | N | WR | avg % | NEVER |
|---|---|---|---|---|
| up (> 0), recorder-first | 7 | 57 % | −1.73 | 0 |
| down (≤ 0) | 17 | 71 % | +0.18 | 3 |
| master only: up / down | 2 / 2 | 100 % / 50 % | +4.95 / −2.56 | |
| batch only: up / down | 5 / 15 | 40 % / 73 % | −4.40 / +0.55 | |
| terciles low / mid / high | 8 / 8 / 8 | 62 / 75 / 62 % | −1.22 / +0.98 / −0.90 | 2 / 1 / 0 |

- **Theory:** new shorts piling in = squeeze fuel (the counter-theory written in the PREREG), and it fits the GAVE_BACK shape (up 0.4–4.7 %, then stopped).
- **Against it:**
  - The terciles are not monotonic: both flanks are worse than the middle, which is a confound pattern.
  - The 3 NEVER losers all had OI falling.
  - The sign flips with the data source: REST says 10 up (50 %, −3.11), the recorder says 7 (57 %, −1.73). VANA, BIGTIME and LAYER are up on REST (+0.02 … +0.33 %) but down on the recorder.
  - The master points the other way (2 / 2 winners with OI up).
- **Locked bar (blocking OI-up):** N 7 < 15 ✗. WR 57 % < BE 69 % ✓. Mean −1.73, but the 95 % day-bootstrap upper bound is +1.92 ✗. 5 days < 8 ✗. LOO −2.84 … −0.11. **Fails. This is not an observe candidate.**

## 7 · FB master (Route B cannot cover it)

- The kline proxy brings F1 / F2 to all 20 master fills.
  - Sell-heavy master fills: 7 · 86 % · +2.79. The other 13: 100 % · +4.95.
  - Surge: 6 · 100 % vs 14 · 93 %.
  - The master gives no support in either direction. With 19 of 20 winners, the master cannot separate anything: only BARD lost, and it had OI −4.1 %, sell share 0.50 and surge 0.66.
- Stamped proxies are listed in §3. The funding, volume-ratio and depth stamps were already screened this morning (B29_FB_WL §4) and came out null.

## 8 · Scouts: as printed (as-booked cohorts) vs the same rule on today's stack

| line | printed today (as-booked) | same rule on today's stack | agree? |
|---|---|---|---|
| FB sleeve gate (DL 348) | 54 · 57 % · −1.51, verdict **OFF** (mixed exits +8/−15 → +5/−10, pre-confirm, pre-filter fills) | master 20 · 95 % · +4.20 (B25 DCR +0.90, B26 −0.32, B27 +0.80) · batch 20 · 65 % · −0.69 (DCR −0.16) | ✗ **disagrees** |
| FB re-size run at 0.2 | 5 · −1.32 | VANA, MEME, BILL, WET, UMA · −1.59 | ≈ |
| FB_CONFIRM revert (DL 428) | KEEP · 8 · 88 % · +3.07 (incl. SIGN / EDGE / PRL, filtered today) | 8 · 88 % · +3.08 · 1 stop (CLANKER … BLESS) | ✓ |
| BANK-TYPE (DL 429) | shallow 7 · 57 % · −1.51 vs deep 23 · 61 % · −1.04 | shallow 5 · 80 % · +1.93 vs deep 23 · 70 % · +0.05 | ✗ **disagrees** (EDGE / DODOX gone, MOVE +4.93 today) |
| M1 shadow (DL 539) | Δ +35.3 pts on 5 priced | Δ **+10.1 on 1 master fill** (BARD) | ✗ (as DL 722) |
| HIGHER_HIGH (DL 540) | REVERT frozen, +14.8 | already reverted (block off); ZKC / FLOCK / STABLE in the cohort | ✓ |
| NEAR_BASE (DL 577) | KEEP, skips −15.8 | filter on in today's stack | ✓ |
| FUNDING_ABOVE_BASE (DL 601) | 1 / 8 | same | ✓ |
| FB_TP6 shadow (DL 604) | 12 · Σ Δ −12.3 (today's walk) | the same 12 batch fills | ✓ |
| FB net TP (DL 653) | 7 / 20 · Σ Δ 0 | same 7 fills | ✓ |
| QUIET_BASE (DL 654) | forward quiet 1 (−11.36) / other 3 (+4.95) | quiet 1 · −11.45 / other 3 · +4.94; whole cohort scored 7 / 40: quiet 2 · 0 % vs other 5 · 80 % | ✓ (theory leaning wrong, N tiny) |
| FBX / FBX_RISK (DL 408 / 531) | SWITCH CANDIDATE frozen (+8/−15) | lower / higher TP on today's 40: every variant loses on master (B29_FB §8); FBX declined DL 679 | n/a (declined) |
| FB_QUICK_TP (DL 721) | 0 / 15 | registration already on today's stack | ✓ |
| OBS-FB1 / OBS-FB2 / non-flat / missed / peak-hours | +8/−15-era observe tables | not kept-fill rules, era STALE (old exit) | n/a |
| DIST gate (DL 586) | 21 · 28.6 % · **−1.09** (includes 4 crash-funding-blocked fills) | 17 · 35 % · −0.02 · DCR −0.078 | ✗ **disagrees** in size |
| DIST RSI1h ≥ 74.07 blocked side | KEEP frozen | same rule | ✓ |
| DIST_CRASH_FUNDING (DL 651) | 4 / 15 · 2 W / 2 L | the rule IS today's stack | ✓ |
| DIST_TP_SHADOW (DL 605) | 16 · Σ Δ TP5 +5.77 / TP8 +3.87 | 14 (BLESS 11-21, PORTAL 11-27 blocked today, both Δ 0) · same Σ | ✓ (N 16 → 14) |
| DIST_TRAIL (DL 647) | 13 · −0.70 → −1.48 | 12 (PORTAL 11-27 out); per-fill Δ not printed | ≈ |
| DIST_BIG_RED (by hand) | — | VERY BIG 3 · 33 % · −0.81 / BIG 5 · 20 % · −1.94 / SMALL 5 · 40 % · +0.57 (13 / 30) | no read due |
| DIST_RSI95 (by hand) | — | ≥ 95: 1 (MEME, in-sample) · < 95: 16 · 38 % · +0.37; 0 forward | no read due |
| DIST_QUICK_TP (DL 721) | 0 / 30 | registration on today's stack | ✓ |

- **Four lines disagree with today's stack:** the FB sleeve gate, BANK-TYPE, M1 and the DIST gate.
- In each case the printed read is more negative, because it counts fills that today's filters block or that ran an older exit.
- None of the four is a kept-fill verdict on today's stack. Read them through the right-hand column.

## 9 · Verdict

- **FLATBASE: nothing.**
  - Route B order flow does not divide winners from losers better than luck. Coverage is batch 17 / 20, with the kline proxy and REST OI on all 40 / 24.
  - Pre-registered: 0 of 11 tests survive Holm, and 4 point the wrong way.
  - Exploratory: 1D + 2D against the null give p ≥ 0.29.
  - The one lean (OI rising into the entry → give-back) fails the bar on N, CI and windows. It also flips with the OI source and the master contradicts it.
  - F5 (bid-heavy book at the base → losers) is the only read in the predicted direction (p 0.08, Holm 0.76). It cannot be checked on the master (no book stamp for imbalance).
  - Re-open: re-read F5 and F3 once the recorder covers ≥ 30 FB fills. That is a re-open trigger, not an observe line.
- **DISTRIBUTION: nothing.**
  - The DIST trigger already selects one order-flow state: sell-heavy surge, OI +27 % in an hour, negative funding, liquidations both ways.
  - Winners and losers share that state, so the squeeze / distribution split cannot be seen in entry flow (D2 / D4 / D5 / D8 degenerate; D3 squeeze set 13 / 16 = the norm, 38 % vs 33 % WR).
  - Exploratory p ≥ 0.19.
  - This is the third null on DIST entries (DL 602, 627, B29_DIST_WL). The losers are give-backs after a real move, not bad entries.
- In-sample haircut: not applicable, since nothing passed.
- **Blind spots:**
  - The FB master has no Route B (proxy only for flow; OI on 4).
  - DIST is missing flow on 2 fills, recorder OI on 7 and positioning on 3.
  - The ENTRY label is not screenable (2 / 3 NEVER fills).
  - Not computed: aggTrade-level detail inside the minute (CVD path, large-trade clusters), the full-book (`fb_*`) bands and the time-of-day × flow interplay.
  - Post-entry flow is descriptive only and was not used (DL 626 / 716 covered the exit side).
  - N ≈ 16–24 per test: any real effect below ~0.4 REACH-rank units is invisible at this N.
