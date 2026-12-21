# HT losers 12-20 — what separates them, every watch line, crowding × a 2D, and the shallow-dip zone × a 2D (research only, DECISION_LOG 798)

**Asks (operator, 12-20):** "Check last HT lost, all last HTs losses … See what differentiates them" · "use all batch + master with current
filter + the 13 new fills + all items in watchlist … with theory of whats the trade about" · "Bought near the spike high … dig deeply" ·
"maybe there is a 2D then there" (crowding) · "maybe a 2D here … you can use backtest! … we dont want a breakeven bot" (shallow dip) ·
"check other variables, starting with obvious RSI, ADX, then all other, ema distance … focus on theory".
**Pre-registration:** reports/HT_CROWD2D_2026-12-20_PREREG.md (crowding 2D + Addendum 1, the zone 2D — each written before its numbers).
**Code / output:** scripts/HT_LOSERS_CROWD2D_2026-12-20.py → _raw.md · scripts/HT_ZONE2D_2026-12-20.py → _raw.md ·
scripts/HT_ZONE2D_VARS_2026-12-20.py → _raw.md. No bot, config or engine change.

## 0 · Prior-study check
| prior | tested | verdict | new here |
|---|---|---|---|
| HT_WL_BT2REAL 12-10 (DL 713) | 2,244 1D / 2D cells, BT 2025 → 2026 → real | nothing (family p 0.148) | the 14 fills since 12-10 |
| HT_BREADTH / BEAR2D 12-10, DL 755 regime, DL 778 months | breadth, BTC state, months | nothing | — |
| DL 580 / 596 / 618 watch lines | crowding, near-high, re-anchored, pre-volume, BTC 5m, burst | collecting | read on today's stack |
| DL 594 / 655 / 662 / 664 / 675 / 678 | dip CUT 0 / 0.7 / 1.4, failed-new-high theory, funnel | cut 0.7 (declared override) | a second variable INSIDE the 0.7–1.4 zone |

## 1 · The trade (theory)
HT buys the first dip after a fresh pump: a FRENZY spike (+5 % in 30 min on ~20× volume), a pull-back ≥ 0.7 % under the spike high, a red
signal candle → long, +6 / −4 / 24 h. The bet: the spike's buyers come back for a second leg. It wins when that demand is still there; it
loses when the spike was a one-off and sellers absorb every bounce — either at once (never worked) or after a partial second leg (gave back).

## 2 · Cohort and loser shapes
44 fills on today's stack + exit (master + B28 re-priced by the 12-10 study, crash-kept; the 14 fills after 12-10 08:56 as traded; the 3
admitted refusals have no ratio → out): 68 % WR · +2.85 %/fill · 14 losers. Since 12-10: 14 fills, 8 W / 6 L.
| loser shape (peak before the stop) | N | median peak | median minutes |
|---|---|---|---|
| never worked (< +1 %): SKYAI 12-20, INIT 12-19, YB, ICNT | 4 | 0.0 % | 4 |
| +1 … +3 then stopped | 6 | +2.2 % | 24 |
| +3 … +5.5 then stopped: ACT, O ×2, INIT 12-13 | 4 | +4.3 % | 23 |

## 3 · Winners vs losers, every variable (86 entry stamps + the two long/short ratios; shuffled-label null, 300×)
| comparison | best variable | family-wise p |
|---|---|---|
| losers vs winners | 5m range position 87 vs 78 | 0.62 |
| never-worked vs rest | signal wait bars 5.5 vs 2 | 0.48 (4 targets) |
| gave-back / mid vs rest | — | 0.99 |
Losers lean "still overheated" (5m RSI 74 vs 66, range position, ADX) — a hint, not a separator.

## 4 · Watch lines (scouts on the 12-20 export)
Dip zone 0.7–1.4 % (DL 678): 2 / 10 zone fills · 1 W 1 L · +0.82; 1 of 15 HT losers since the cut (−4.4 of −59.2 pts) · CROWDED_LONGS
14 · 64 % · +2.44 vs 15 · 27 % · −1.29 (as traded, scout cohort) · NEAR_SPIKE_HIGH 3 · 33 % vs 26 · 46 % (information only) · REANCHORED
1 fill · PRE_VOL_SURGE 13 · 46 % vs 16 · 44 % · BTC5M_UP 11 · 45 % vs 18 · 44 % · BURST_REJECTION 0 zone fills · TP +6 gate FROZEN KEEP
(12-15) · ⚠ DL 717 8× revert ② FIRED (alert only): 12-19 bot −20.1 % of start-of-day equity, HT's share −6.4 %; ① 13 / 15 · +1.45 %.
Not run: the 12-10 frozen re-open triggers #4 / #9 (need kline features for the 14 new fills).

## 5 · Crowding — and the pre-registered 2D
On today's stack + exit the scout's split shrinks: all 44 crowded 26 · 73 % · +3.36 vs not 18 · 61 % · +2.11 (Δ +1.25, day-bootstrap
90 % −1.5 … +4.9, P(Δ ≤ 0) 0.24); to 12-10 not-crowded did better (12 · 83 % · +4.29 vs 18 · 67 % · +2.72); after 12-10 crowded 8 · 88 %
· +4.80 vs not 6 · 17 % · −2.25. Most of the scout's gap was the 12-03 → 12-06 crash days the DL 693 guard now blocks.
| theory (crowded − not, before 12-10 → after) | result | family-wise p |
|---|---|---|
| T1 BTC far below its 30-day high | all fills in the low half both periods — cannot separate them | 0.997 |
| T2 BTC 24 h up / down | flips sign in BOTH halves between periods | 0.33 |
| T3 BTC 4 h trend | never > 0 on these fills — untestable | — |
| T4 dip depth / T5 run size | flip sign between periods | 0.998 / 0.95 |
| exploratory: crowding × 75 stamps | best BTC off 24 h low | 0.78 |
**The switch is in time; no recorded variable moves with it.**

## 6 · "Bought near the spike high" and the shallow-dip zone × a 2D (backtest)
Real 44: fill within 1.4 % of the high 5 · 40 % · −0.11 vs 39 · 72 % · +3.23; by decision dip: ≤ 1.4 % 8 · 50 % · +0.92 (weakest), then
non-monotonic (3–4 % 6 · 50 % · +1.15, > 4 % 9 · 89 % · +4.88). Refusals < 0.7 % since DL 608 priced 2 · −4.0. Backtest (12-10, today's stack
+ exit, crash-kept): zone 0.7–1.4 % 2025 30 · 43 % · +0.13 (rest 90 · +0.22) · 2026 50 · 32 % · −0.82 (rest 166 · −0.11).
| pre-registered (cut frozen on the 2025 zone) | 2025 high − low | 2026 | real zone (6) | family-wise p (2025) |
|---|---|---|---|---|
| Z1 hours since the 6 h high | −0.99 | +0.05 | 2 · −4.10 vs 4 · +6.00 | 0.99 |
| Z2 5m RSI > 67.9 | +2.34 | −0.54 | 4 · +3.47 vs 2 · +0.95 | 0.63 |
| Z3 last-hour volume > 2.14× | −3.68 | +0.22 | 3 · +6.00 vs 3 · −0.73 | 0.17 |
| **Z4 BTC 1 h return > 0** | **+2.61** | **+0.87** | 3 · +2.63 vs 3 · +2.63 | **0.52** |
| Z5 run > 23.3 % | −1.71 | +0.36 | 5 · +3.98 vs 1 · −4.10 | 0.85 |
Exploratory (33 features, median, 2025 zone): best ADX (−5.02 in 2025, −0.33 in 2026), family p 0.18. Terciles, by year, vs deeper dips
(28 variables): RSI flips (2025 high RSI +1.97, 2026 −0.51) · ADX strong in 2025 (high ADX −3.08 vs low +3.12) and flat in 2026 (−0.04) ·
EMA13 distance +3.19 / +0.52 and the deeper dips show it too · 9 of 28 keep the same sign in both years (chance ≈ 14).
**Closest:** Z4 — inside the zone, BTC down over the last hour → 2025 13 · 31 % · −1.35, 2026 25 · 28 % · −1.25; BTC up → +1.26 / −0.38.
Same sign both years and the bad half negative both years, but family-wise p 0.52 (fails ①) and BTC 1 h is market-wide (day units).

## 6b · Zone × BTC 1 h — the effect in master, current batch and backtest (scripts/HT_ZONE_BTC1H_2026-12-20.py → _raw.md)
DOWN = BTC fell over the hour before the fill (last closed 5m bar vs 12 bars earlier). Real = crash-kept, today's exit; BTC 1 h from the scout 5m cache.
| set | zone DOWN | zone UP | dip > 1.4 DOWN / UP |
|---|---|---|---|
| backtest 2025 | 13 · 31 % · −1.35 | 17 · 53 % · +1.26 | 47 · +0.25 / 43 · +0.18 |
| backtest 2026 | 25 · 28 % · −1.25 | 25 · 36 % · −0.38 | 92 · −0.44 / 74 · +0.30 |
| master B25–B27 | 1 · KGEN +5.99 | 1 · AKE +6.00 | 9 · 89 % · +5.04 (all) |
| current batch B28 → 12-20 | 3 · 33 % · −0.82 (KAVA −4.10 · BULLA +6.00 refusal priced · O −4.37) | 3 · 67 % · +2.64 (EVAA −4.10 · MUBARAK +6 · POWER +6) | 26 · 65 % · +2.56 (all) |
| HT before → after refusing zone-DOWN (one size 1.46) | DCR %/day | max DD | worst day |
|---|---|---|---|
| backtest 2025 (120 → 107) | −0.006 → +0.073 | −47.6 → −40.6 % | −12.0 → −12.0 % |
| backtest 2026 (216 → 191) | −0.442 → −0.277 | −88.0 → −80.8 % | −18.0 → −18.0 % |
| master (13 → 12) | +4.88 → +4.38 | 0 → 0 % | 0 → 0 % |
| current batch (34 → 31) | +3.45 → +3.55 | −11.4 → −11.4 % | −6.0 → −6.0 % |
Reading: the backtest says refuse (both years better, DD lower); the real fills are 4 DOWN vs 4 UP — too few to say anything (master loses a
winner, the batch gains a little). In 2026 the deeper dips show the same BTC-down effect (−0.44 vs +0.30), so part of it is a general
"BTC falling" effect on HT, not a zone-only one. Family-wise p 0.52 → observe line (DECISION_LOG 799), not a filter.

## 6c · "A shallow dip needs BTC rising" (TAILWIND: refuse zone fills unless BTC 1 h > +0.10 %) — detailed review (PREREG Addendum 2; idea POST-HOC; scripts/HT_ZONE_TAILWIND_2026-12-20.py → _raw.md)
| check | result | passes? |
|---|---|---|
| P1 dose (zone, BTC 1 h buckets, 2 years) | ≤ −0.20: 18 · −2.41 · −0.20…−0.05: 14 · +0.64 · ±0.05: 14 · +0.23 · +0.05…+0.10: 9 · −2.90 · +0.10…+0.20: 12 · +1.92 · > +0.20: 13 · −0.21 — not monotone; only "BTC down > 0.2 %" is bad in both years (5 · −2.08 / 13 · −2.54) | no |
| P2 zone vs deeper dips (tailwind − not) | zone +1.40 / +2.01 · deeper dips +0.96 / +0.80 — larger in the zone, but deeper dips show it too | partly |
| P3 other horizons | 30 min 2026 only (+2.60) · 4 h flips (2025 −0.92, 2026 +2.63) | no |
| P4 cuts +0.05 / +0.10 / +0.15 / +0.20 | 2025 +1.57 / +1.40 / +1.05 / +1.05 · 2026 −0.25 / +2.01 / +0.95 / −0.46 — 2026 flips at both neighbours | no |
| luck test incl. the 12-split search | family-wise p 0.65 | no |
| P5 refused cohort, locked bar (backtest) | 55 · 53 days · WR 31 % (< 40) · avg −1.04 · P(mean < 0) 0.950 · top day 5 % | borderline yes |
| P6 unseen (12-14 rebuild after 11-17) | zone 5: tailwind 2 · +1.17 vs not 3 · +2.63 — opposite (tiny) | no |
| real zone fills | kept 4 · 75 % · +3.48 vs refused 4 · 50 % · +0.88 (= the DL 799 split; the same four refused) | too few |
Before → after (one size 1.46, DCR %/day · max DD): backtest 2025 −0.006 → +0.043 · −47.6 → −36.8 % · 2026 −0.442 → −0.186 · −88.0 → −75.3 % ·
2 years −0.210 → −0.064 · −88.0 → −77.8 % · master +4.88 → +4.38 · current batch +3.45 → +3.55 (−11.4 % both). The DL 799 line and the whole-zone
cut back to 1.4 sit close (2 years −0.091 / −0.096). **Verdict:** the tailwind version fails its own robustness checks (dose, horizons, neighbouring
cuts, luck, unseen data) — its better backtest total comes from a fitted cut. Not built as a second line; the DL 799 line stays as registered.

## 6d · The shallow-dip filter — theory-driven variants (PREREG Addendum 3; scripts/HT_SHALLOW_VARIANTS_2026-12-20.py → _raw.md)
Theory: from a shallow dip HT reaches +6 only by breaking the spike high again — needs a real reset (dip large vs the coin's normal move / its run)
and fresh buyers (coin strength, market). Five variants × three cuts fixed in advance; judged on HT's daily compound return (one size 1.46).
| variant (refuse …) | ΔDCR 2025 / 2026 (three cuts) | all 3 cuts both years? | master / current batch |
|---|---|---|---|
| V1 dip < 0.5 / 0.75 / 1.0 × 5m ATR | +0.015/+0.031 · +0.053/+0.203 · −0.089/+0.404 | no | refuses mostly winners: master +4.88 → +3.73 / +2.28 / +1.78 · batch +3.45 → +2.45 / +2.65 / +2.39 |
| V2 dip < 3 / 5 / 8 % of the 24 h run | −0.059/+0.037 · −0.034/+0.276 · −0.118/+0.488 | no | master → +4.21 / +1.09 / +1.00 · batch → +2.69 / +2.79 / +1.15 |
| V3 zone ∧ BTC 1 h < −0.10 / −0.20 / −0.30 % (post-hoc) | +0.019/+0.150 · +0.044/+0.163 · +0.026/+0.125 | **yes** | master none · batch −0.10: 1 W 1 L → +3.37; −0.20 / −0.30: none |
| V4 zone ∧ coin vs BTC below median / third / quarter | +0.034/+0.107 · −0.011/+0.041 · −0.005/−0.019 | no | batch 2 W refused → +2.92 |
| V5 zone ∧ breadth bear > 60 / 70 / 80 % | +0.005/+0.117 · +0.005/+0.087 · −0.012/+0.016 | no | master 1 W · batch 1 L |
Luck test over the 15 rules (best rule's worse-year ΔDCR): V1 0.75 × ATR p 0.61 · V3 −0.20 p 0.69 — nothing beats chance. Unseen 12-14 rebuild:
V3 −0.10 refuses 1 winner, −0.20 / −0.30 none (V1 / V2 / V4 / V5 unreadable there).
**Reading:** "dip vs ATR / vs the run" is the strongest theory on 2026 backtest numbers but fails 2025 at one cut and would cut HT's REAL edge
hard (it refuses mostly +6 winners in master and batch — daily compound −0.7 to −3.9 %/day). The only variant that holds at all three cuts in both
backtest years is V3, the BTC headwind: zone fills while BTC fell > 0.2 % in the hour lose 18 · 17 % · −2.41 (both years), but they are rare
(~9 a year), so HT's backtest DCR moves only −0.210 → −0.110 %/day; real fills have 0 such cases yet. Post-hoc origin + luck p 0.69 → an OBSERVE
read at most (inside the DL 799 line's DOWN group), not a filter. → Built as a display-only sub-row of the DL 799 line (operator, 12-20): "of which BTC fell > 0.20 %", no bar of its own.

## 7 · Verdict
**NO CHANGE, no new line built.** No entry variable separates HT's losers (p 0.48–0.99); crowding has no 2D that explains its switch;
the shallow zone has no second variable that passes. The 0.7 cut stays under its frozen DL 678 gate (first 10 zone fills avg ≤ 0 or WR
≤ 40 % → back to 1.4; 2 / 10). Candidate (built as an OBSERVE line, DECISION_LOG 799): Z4 (zone × BTC 1 h down) failed only on confidence → pre-registered OBSERVE line (frozen cut BTC 1 h return ≤ 0, day units), scripts/scout_ht_dip_zone_678.py. The 8× alarm is
reported for the operator's decision (the day's loss came from other sleeves).
**Caveats:** 44 real fills; master / B28 P&L re-priced by the 12-10 study, newer fills as traded; the ratios exist on Binance for 30 days
only (no backtest of crowding); real zone dips are the 12-10 rebuild where no stamp exists; the backtest is pessimistic on HT as a whole
(only the relative read counts).
**Deviations from the pre-registration (deep review; no verdict changes — nothing passes):** the crowding null shuffles single fills, not days; the day-unit reads promised for T1–T3 / Z4 were not built; the zone real check uses the 12-10 cohort's 6 zone fills (real_feats.pkl), not the 44 + refusals; the tercile cuts in HT_ZONE2D_VARS come from both years pooled (exploratory). HT_SHALLOW_VARIANTS shuffles net within each year (Addendum 3 said across all fills); the BTC1H / VARIANTS max-DD columns start at the first day's close (no 1.0 start), so a first-day loss is not in DD — no verdict depends on DD.
