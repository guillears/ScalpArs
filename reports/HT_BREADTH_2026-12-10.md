# WILLY_HT × market breadth (bearish % > 80) — 2026-12-10, research only

**Question (operator):** do FRENZY_WILLY_HT longs opened when the market is broadly bearish (`entry_bear_pct` > 80, the EXH_BEAR80 cut
mirrored for longs) do worse? **Trigger:** SKYAI HT 12-10 08:55 (bear 91.1, −4.03 stop in 12 min). It is in-sample here; no cut was fitted to it.
**Pre-registration:** reports/HT_BREADTH_2026-12-10_PREREG.md (written before any outcome). **Code:** scripts/HT_BREADTH_2026-12-10.py ·
**data:** reports/HT_BREADTH_2026-12-10_data/ (real_fills.csv, bt_fills.csv, reads.csv, before_after.csv).

## 0 · Prior-study check
| prior | what it tested | verdict | new here |
|---|---|---|---|
| HT_TP6_WL_2026-11-18 | median-cut breadth, backtest, old exit | no separator | fixed 80 / 90 cuts, today's exit + filters + crash guard |
| B28 review 12-09 (80-variable W/L) | entry_bear_pct among 80 variables, B28 | nothing | master + backtest + windows + bar |
| DL 693 MARKET_CRASH | BTC/ETH crash state, "breadth live-only, not in the rule" | guard armed | breadth rebuilt for the backtest; overlap with crash |
| EXH_BEAR80 (DL 643/644/650) | same statistic, short side | armed (declared override) | long side |

## 1 · Method
- **Breadth** = share of the top-50 USDT perps (24 h quote volume) whose 5m EMA20 fell > 0.02 % over 3 bars — the market falling over the
  last ~15 min, not a bear market. Real fills: the bot's stamp. Backtest: the EXH_BREADTH_2026-11-25 rebuild (local 5m store, last closed bar).
  Parity on the 13 real fills both could score: corr 0.988, median |diff| 3.5 pts, same side of 80 on 92 %.
- **Real fills on today's stack:** the B28 review cohort (ht_cohort.csv: master B25/B26/B27 + B28, today's HT filters, +6 / −4 / 24 h exit)
  + the one HT fill after B28 (SKYAI, booked). **B28 after MARKET_CRASH reproduced: 19 · 74 % · +3.32, DCR +2.50 %/day** (matches the review).
- **Backtest:** the 2025-02 → 2026-11 HT backtest used for DL 693 (HT_FILTER_THEORY_AUDIT BACKTEST rows, today's filters), 342 → 336 after crash.
- **Coverage:** real 38 of 41 stamped; the 3 B28 admitted NEAR_HIGH refusals carry no stamp and the 5m store is too thin in late Nov to
  rebuild them → UNSCORED (never "rest"; kept in both arms of the before → after). Backtest 342 / 342 scored.
- **Units:** UTC day = one window (market-wide variable); 6 h-gap episodes also counted. Bootstrap resamples days (4,000). Shuffled null =
  breadth rotated by a random offset over the time-sorted fills (keeps clustering), most negative zone − rest Δ over the 4 reads, 2,000 shifts.
- Breakeven WR (crash-kept fills): real 40.5 %, backtest 40.3 % (theory 40 %).

## 2 · R4 — overlap with MARKET_CRASH (before the guard)
| source | bear > 80 fills (days) | crash already blocks | their avg | bear > 80 on crash-kept |
|---|---|---|---|---|
| real | 10 (10) | 2 | −3.98 | 8 · +3.66 |
| backtest | 29 (27) | 0 | — | 29 · +1.28 |
The crash guard (hours-scale BTC/ETH state) and breadth (15-min market move) barely overlap on the fills. Everything below is after the crash guard.

## 3 · Reads (N · WR · avg % · Σ · days; zone vs rest; zone-mean CI by day bootstrap)
| source | read | zone | days | rest | zone 95 % CI | P(zone < 0) | Δ 90 % CI |
|---|---|---|---|---|---|---|---|
| real all (30 scored) | **R1 > 80** | 8 · 75 % · +3.66 · Σ +29.3 | 8 | 22 · 73 % · +3.24 | −0.11 … +6.35 | 0.03 | −2.74 … +3.20 |
| | R2 > 90 | 6 · 67 % · +2.88 | 6 | 24 · +3.47 | −0.72 … +6.47 | 0.10 | −4.15 … +2.88 |
| | R3 top third (> 59) | 10 · 70 % · +3.12 | 9 | 20 · +3.46 | −0.28 … +6.32 | 0.03 | −3.80 … +3.24 |
| | R3 sign bear > bull | 15 · 60 % · +2.06 | 11 | 15 · 87 % · +4.63 | −0.30 … +4.56 | 0.05 | −5.22 … +0.28 |
| master (13) | R1 > 80 | 4 · 100 % · +6.35 | 4 | 9 · 78 % · +3.77 | +5.99 … +7.07 | 0.00 | +0.47 … +5.16 |
| B28 + post (17) | R1 > 80 | 4 · 50 % · +0.97 | 4 | 13 · 69 % · +2.87 | −4.06 … +6.00 | 0.31 | −6.14 … +2.76 |
| | R2 > 90 | 3 · 33 % · −0.71 | 3 | 14 · +3.09 | — | 0.75 | −7.73 … +2.40 |
| | R3 sign | 8 · 38 % · −0.30 | 5 | 9 · 89 % · +4.84 | −4.09 … +2.64 | 0.60 | −8.80 … −1.94 |
| backtest (336) | **R1 > 80** | 29 · 52 % · +1.28 · Σ +37.1 | 27 | 307 · 38 % · −0.24 | −0.72 … +3.20 | 0.11 | −0.30 … +3.26 |
| | R2 > 90 | 4 · 75 % · +4.01 | 3 | 332 · −0.15 | −3.40 … +7.43 | 0.04 | −3.23 … +7.57 |
| | R3 top third (> 56) | 107 · 40 % · +0.01 | 95 | 229 · −0.16 | −0.88 … +0.93 | 0.50 | −0.80 … +1.10 |
| | R3 sign | 168 · 41 % · +0.09 | 139 | 168 · −0.30 | −0.63 … +0.82 | 0.40 | −0.47 … +1.23 |

**Dose-response (R3 thirds):** real low +3.95 · mid +2.98 · high +3.12 (flat); backtest low −0.03 · mid −0.28 · high +0.01 (flat).
Only B28 + post is monotone (low +4.26 · mid +1.96 · high +0.96, 4 days each) — 17 fills, contradicted by master and backtest.
**Shuffled null** (deviation from the PREREG: a circular shift of the day order and the most NEGATIVE gap, one-sided — the PREREG said permuted window labels and the largest absolute gap; the verdict holds either way)**:** real most negative Δ −2.57, p 0.16; backtest +0.16 (no read is even negative), p 0.88.
**Backtest by half-year, R1 zone vs rest:** 2025-H1 −1.66 (5 d) vs −0.55 · 2025-H2 +4.32 vs +0.43 · 2026-H1 +1.96 vs −1.05 · 2026-H2 +0.75 vs +0.02
→ the zone is worse than the rest in 1 of 4 halves, better in 3.

## 4 · Locked bar on R1 (bear > 80)
| check | real all | backtest |
|---|---|---|
| WR < breakeven (40.5 / 40.3 %) | 75 % ✗ | 52 % ✗ |
| avg < 0 at 95 % (day bootstrap) | +3.66, P 0.03 ✗ | +1.28, P 0.11 ✗ |
| ≥ 8 windows | 8 ✓ | 27 ✓ |
| no day / pair ≥ 50 % of loss | 50 % / 50 % ✗ | 7 % / 7 % ✓ |
| N ≥ 15 | 8 ✗ | 29 ✓ |
**Fails on every source.** The zone mean is positive in real fills and in the backtest; the backtest zone beats the rest.

## 5 · Before → after at one size (HT 0.75 × 0.24375 × 5 = 0.914 of the account; block R1; unscored fills kept)
| block | fills | DCR %/day | max DD % | worst day % | LOO (Σ % of account removed) |
|---|---|---|---|---|---|
| master B25 | 8 → 5 | +1.74 → +0.87 | 0.0 → −3.7 | 0.0 → −3.7 | −17.8; −11.0 without BLUR 10-30 |
| master B26 | 5 → 4 | +4.46 → +3.10 | 0.0 → 0.0 | 0.0 → 0.0 | −5.5 (one fill, KGEN) |
| master B27 | 0 kept | — | — | — | — |
| B28 | 19 → 16 | +2.50 → +2.22 | −3.7 → −3.7 | −3.7 → −3.7 | −7.2; −1.7 without EVAA 11-29 |
| B28 + post (to 12-10) | 20 → 16 | +2.22 → +2.12 | −3.7 → −3.7 | −3.7 → −3.7 | −3.6; +1.9 without EVAA |
| backtest 2025-26 | 336 → 307 | −0.11 → −0.15 | −70.3 → −71.3 | −11.3 → −11.3 | −33.9; −27.1 without the top |
The block lowers the daily compound return in every block; no haircut needed (there is no gain to haircut).

**SKYAI's own contribution:** it is the only post-B28 HT fill and it is in the zone (bear 91.1, −4.03). Real R1 zone with it 8 · +3.66,
without it 7 · +4.76. It moves the B28 + post block from "block costs −7.2 % of account" to "−3.6 %"; it does not change any verdict.

## 6 · What it means
The theory (market-wide sell flow keeps the dip falling) does not show in the data: HT longs opened with > 80 % of the market falling
won 75 % in real fills and 52 % in the backtest (vs 38 % for the rest). The plausible counter-mechanism — a 15-minute market flush is the dip
HT is built to buy, and the coin's own spike demand dominates a 24 h hold — fits better. The only negative pocket is B28 + post (4 zone fills,
50 %, incl. SKYAI); master (4 fills, all won) and the backtest (29 fills, 27 days) point the other way. The B28 sign read (bear > bull, Δ CI
−8.8 … −1.9) is one of four reads on 17 fills / 5 zone days, reverses in master and backtest, and the null over the four reads is p 0.16 — noise.
The crash guard already catches the two real breadth fills that were part of a real crash (both lost).

## 7 · Blind spots
- Backtest breadth is a rebuild, not the engine: pairs limited to the local 5m store, closed bar vs the engine's forming bar, no Alpha /
  new-listing exclusions (parity 0.988 on 13 fills; EXH study 0.955 on 400).
- 3 B28 admitted refusals unscored (store too thin late Nov) — they won +6 each; kept in both arms.
- Real N is small: 8 zone fills on 8 days; master per batch has 4 / 1 / 0 zone fills.
- Not read (not pre-registered): breadth direction (rising / falling), BTC 5m RSI (SKYAI 15.6), tradeable-universe breadth, liquidations.
  BTC 1h RSI / 24 h-high / 4 h return were read in the B28 review (item 12).
- Backtest net uses the HT_FILTER_THEORY_AUDIT +6 / −4 / 24 h column with its own cost model; post-B28 SKYAI is booked.
- Window = UTC day; every zone day had one fill, so day and episode counts agree (8 / 8 real, 27 / 28 backtest).

## 8 · Verdict
**Refuted.** R1 fails the locked expectancy bar in real fills and in the backtest; the zone does better than the rest in master, the pooled
real fills and 3 of 4 backtest half-years; blocking it lowers the one-size DCR in every block. No filter, no observe line (the master and the
backtest both refute it — a forward line would only re-test a refuted cut). **Re-open trigger:** forward HT fills with bear > 80 on ≥ 8 distinct
days averaging < 0 (frozen cut 80, read in day units). SKYAI is one of these and stays in-sample.
