# WILLY_HT FAILED_SPIKE audit — correct filter, or something else? (2026-11-29, research only)
**Verdict: 🟡 keep, not proven.** The forward refusals alone (34 · −2.09) pass the locked loss bar, but the filter's own pooled effect on setups the other two filters pass (40 · −0.40, P(mean < 0) 0.72) does not; it is KEEP by the frozen gate, not by proof. Its mechanism is not proven, no separator of winners vs losers inside the refusals was found, and no alternative beats it. Cells are N · win rate · average net % on ONE walker: +6 net / −4 / 24 h, entry = 1m open x 1.001, funding in. HT break-even win rate ≈ 41 %.

## Prior studies (read before running)
| Study | Date / exit | Verdict then | New here |
|---|---|---|---|
| DL 509 / 511 (+ theory test) | 11-09 / V2b | holders-underwater theory; HT zone 29 · −0.31 vs 6 · +3.00, too few | dose, proxies |
| DL 527 | 11-11 | armed (in-sample on B25) | 2.5 weeks forward |
| DL 547 | 11-14 | B26 filter off +5.04 vs on +2.12 %/day (6 fills) | – |
| PARITY 11-19 | – | live = rebuild 47 / 47; **49 of 49 fills carry the stamp** | – |
| THEORY 11-19 / 2D 11-21 / DL 600 | +5 | 90 combos and 1 filter set fail; burst only | separators inside refusals |
| DL 608 / 628 | +6 | HT gate frozen KEEP 11-22 (23 · 13 % · −2.90), not touched | – |
| DL 655 | 11-27 / +6 | backtest zone 462 · −0.29, P 0.89, not proven | 12 cuts + 12 alternatives |

## Parity and coverage
1,142 backtest rows re-price within 0.05 on 1,140; live refusals agree with the pricer on 31 of 32 sides (−1.97 vs −2.28); the C block has the same sign on 12 of 13 fills. **vs_vwap is stamped on all 62 real fills** (the "before 11-12 is empty" premise is false: the theory audit's fill rows were NULL by its own loader).
Anchor recovered exactly from 5m bars on 94 % of A, 86 % B, 69 % C, 79 % D (else the spike is older than 6 h). Blind spots: OI / taker-ratio / breadth on the backtest refusals, sub-minute paths, funding signal. Features scored on refusals: 28 path + 41 live stamps.

## Winners vs losers, per block
| Block | All | Deep (≤ −1) | Shallow (−1 … 0) | W / L medians: vs · bars since spike · RSI 5m · 60m return |
|---|---|---|---|---|
| A live refusals (11-12 → 11-28) | 34 · 21 % · −2.09 (LOO −2.34 … −2.03; P mean < 0 = 1.00; 13 days) | 23 · 26 % · −1.57 | 11 · 9 % · −3.18 | −1.6 / −1.3 · 2 / 1 · 57 / 66 · 3.3 / 5.8 |
| X MMT 11-28 (server log, extra) | 1 · 0 % · −4.10 | | −0.03 | – |
| B master fills in the zone (traded before arming, all B25) | 34 · 41 % · +0.09 | | | −1.6 / −0.8 · 2 / 1 · 59 / 67 · 2.5 / 4.7 (with C: zone W 14 L 20) |
| B FS-kept = stack_keep | 15 · 73 % · +3.41 (B25 8 · +4.92 · B26 6 · +2.65 · B27 1 · −4.10) | | | – |
| B today (all three filters) | 12 · 92 % · +5.29 | | | – |
| C current batch, all kept by FS | 13 · 46 % · +0.55 (today 10 · 60 % · +1.95; zone 0) | | | W 17 L 11 with B kept: 1.6 / 2.2 · 3 / 3.5 · 68 / 80 · 8.7 / 11.5 |
| D backtest refused (NH + BURST pass) | 462 · 37 % · −0.29 (P 0.89, CI −0.74 … +0.17) | 199 · 33 % · −0.70 | 263 · 41 % · +0.03 | −0.7 / −0.8 · 1 / 1 · 59 / 58 · 2.4 / 2.7 |
| D kept | 260 · 40 % · −0.02 (CI −0.63 … +0.60) | | | 1.6 / 1.4 · 2 / 3 · 75 / 74 · 8.1 / 8.0 |

Refused WORKED share is high (A 79 %, deep 70 %, shallow 100 %): these usually print +1 % and then give it back (median reach +2.3 %, B kept +6.9). The loss is a failed continuation, not a "never worked".

## Is there a winner / loser split inside the refusals? No
| Screen (family-wise p, pooled-variance max-stat, 1,000 shuffles) | WORKED | REACH | NET |
|---|---|---|---|
| D refusals, first half (230, 1,502 tests) | 0.38 | 0.15 | 0.14 |
| …its best pairs on the second half | t +0.37 | −1.76 (flips) | +0.23 |
| D kept (260) | 0.98 | 0.55 | 0.67 |
| A refusals, stamps + path (34, 2,457) | 0.31 | 0.96 | 0.89 |
| B + C zone (34) / kept (28), stamps | 0.61 / 0.84 | – | 0.48 / 0.09 |
| D by day, BTC variables (313 days) | – | – | 0.84 |
With 7 winners in A, no cell holds more than 10 a side. The best-looking A cell (age > 1.5 bars, small volume) fails its own null. The kept set's adx_delta line is the closest (p 0.09 on 28): not confirmed, in-sample.

## Is it causal or a proxy?
- **T1 (underwater holders):** dose-response in D is not monotone (−0.5 … −0.8 below −1, **+0.03 in the −1 … 0 band, +0.50 at 1–3**). Live contradicts it: A's shallow band is the worst (9 %).
  Anchor age ≤ 3 bars: refused 303 · −0.15 vs kept 126 · −0.03 (gap 0.12). 4–12 bars: 14 · −1.84 vs 54 · +0.40. The large gap sits in the LONG anchors, but on 14 trades.
- **T2 (red bar) / T3 (stretch):** the gap does not vanish inside strata of red-bar size, close location, age, distance off the high, 60m return, ATR, RSI (raw +0.27, stratified +0.26 … +0.53, null p 0.08 – 0.24). No test shows it is a proxy for any of them, but this is too weak to tell: the raw gap itself is not significant in D either (CI −0.46 … +1.01).
- **T4 (market):** D gap +0.91 with BTC daily up (CI −0.18 … +2.00), −0.23 with BTC down.
- **Real gap** (all setups, B + A zone 68 vs kept 28): −1.00 vs +2.08, gap +3.08 (CI +1.06 … +4.79). Among NEAR_HIGH / BURST passers: zone 40 · 38 % · −0.40 vs kept 22 · 77 % · +3.77, gap +4.17. Caveat: the other two filters and the +6 exit were picked on these same fills; the kept 22 is small and in-sample.
- **The B zone and A disagree:** B zone passers (10-23 → 11-11, traded) 20 · 50 % · **+0.98**; A passers (11-12 → 28) 20 · 25 % · −1.78. The rebuild in the same windows: zone 31 · −0.16 then 12 · −2.38. The refusals became losers in the period after arming; blocking them in B25 would have cost about +20 points.
- **Out-of-sample test of the filter = A** (armed 11-11; every A refusal is later): N 34, win rate 21 % < 41 %, P(mean < 0) 1.00, 13 days, 31 hour-windows, top pair 11 % of the loss → these forward refusals clear the locked bar, but they include setups the other filters refuse anyway and their averages had been seen before the pre-registration; the pooled marginal cohort (40 · −0.40) is P 0.72 and fails it.

## Alternatives (backtest, NH + BURST kept on; month-shuffle p, family p in brackets)
| Rule | Blocked | Kept | gap · p · family p | Kept by half-year |
|---|---|---|---|---|
| vs ≤ 0 (today) | 462 · −0.29 | 260 · −0.02 | +0.27 · 0.21 (1.00) | −0.81 · +0.78 · −1.08 · +0.47 |
| vs ≤ −1 | 199 · −0.70 | 523 · +0.00 | +0.69 · 0.036 (0.71) | +0.13 · +0.52 · −0.29 · −0.09 |
| vs ≤ −3 | 125 · −0.66 | 599 · −0.09 | +0.57 · 0.15 (0.97) | |
| shallow only (−1, 0] | 263 · +0.03 | 459 · −0.31 | −0.34 · 0.80 | |
| 60-min VWAP, same N | 462 · −0.43 | 260 · +0.23 | +0.65 · 0.040 (0.71) | +0.03 · +0.65 · +0.46 · −0.16 |
| anchor that includes the run-up · 4h / 6h VWAP · red bar · close location · off-high · 60m return · RSI · age (same N) | | | −0.53 … +0.23; p ≥ 0.2 | none |
None survives the family null. The best two (cut −1 and 60-min VWAP) look better than today's cut in the backtest but the shallow band they would re-admit is the worst band live (A 11 · 9 % · −3.18; B 16 · 31 % · −0.91).

## Before → after (0.61 x equity per trade, one size; one open trade per coin; calendar days of each block)
| Block | No FAILED_SPIKE | Today | Deep only (≤ −1) |
|---|---|---|---|
| D 1,142 | 722 · −0.19 · Σ −137 · DCR −0.18 · DD −84 | 260 · −0.02 · Σ −5 · −0.02 · −44 | 523 · 0.00 · Σ +2 · −0.03 · −57 |
| B master | 32 · +2.59 · Σ +83 · +2.03 · −5 | 12 · +5.29 · Σ +63 · +1.57 · 0 | 21 · +2.71 · Σ +57 · +1.39 · −3 |
| C current | 10 · +1.95 · Σ +19 | 10 · +1.95 · Σ +19 (nothing in zone) | 10 · +1.95 |
| A + B kept + C | 42 · +1.13 · Σ +47 · +0.91 · −9 | 22 · +3.77 · Σ +83 · +1.63 · −3 | 32 · +1.63 · Σ +52 |
Today LOO +3.60 … +4.15 (A + B kept + C). 30–50 % haircut for B-in-sample: today's kept avg ≈ +1.9 … +2.6 at best. In the master alone the filter COSTS total points (+83 → +63) and buys drawdown (−5 → 0).

## Plain WILLY (secondary, its own exit)
Priced refusals by FAILED_SPIKE 22 · 64 % · −0.83; sole 8 · 62 % · −0.91 (gate frozen KEEP). Master zone cannot be priced from the pool (stack_pct empty on blocked rows); kept avg +1.1 (B25) … −0.3 (B27).

## Contradictions with earlier statements
1. "FAILED_SPIKE input is missing before 11-12": false; every real fill has it. So the 11-28 theory audit kept set "≈ +1.96 on 37" mixes 19 zone fills (47 % · +0.71) with 18 truly kept (72 % · +3.27) (late-minute pricing; at the entry minute 20 · +0.98 and 22 · +3.77).
2. "19 % win rate": pricer 6 of 32; here 7 of 34 = 21 %, −2.09 (−2.28 by the pricer).
3. "Losses sit in deep failures": backtest yes, live no (shallow is worst).
4. "About +2 % per HT trade" vs "+0.35 on 62": all-fills at today's exit +0.99 (62, filters off), today's filters +3.77 (22).

## Caveats
The pre-registration fixed |Welch t|; the screens use a pooled-variance statistic (changed after a first run because the unpooled one inflated its null). The era split, marginal and gap numbers (_extra.py) are post-hoc. The pre-registration was written the same evening and not committed ahead. Real cells 7–22 trades; A is 2.5 weeks; NH / BURST flags for A use a 6 h-high proxy; path on 1m bars, paper entries; kept / zone comparisons are in-sample for B25 and the +6 exit; overlapping trades in the A + B + C rows are not de-duplicated across sleeves.

## Recommendation (nothing changes without the operator)
Keep FAILED_SPIKE at ≤ 0. Do not move the cut: the −1 variant is an in-sample improvement whose re-admitted band is the live worst. The frozen gate's KEEP stands; the marginal effect is unproven. Re-read only with ≥ 30 more forward refusals.
