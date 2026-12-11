# No-spot short as its own sleeve — winners vs losers, second pass (2026-12-11, research only, no bot change)

## Plain answer
1. **No sleeve.** Nothing meets the locked bar. The no-spot short loses on the real forward signals (63 setups · WR 40 % vs breakeven 46 % ·
   **−0.80 %/trade**) and is about breakeven-to-negative in the backtest at today's exit (2,699 trades · −0.12; HOLDOUT −0.04).
2. **None of the 8 frozen theories passes.** Two of them (OI not rising, sellers in control) are positive on HOLDOUT, but they are negative on
   DESIGN, do not beat their family null (p_fw ≥ 0.07), and the "sellers in control" rule flips sign on the real cohort.
3. **The exhaustive market × coin 2D screen finds nothing.** Forward direction (DESIGN → HOLDOUT): 0 of 252 testable cells pass (the best t is 1.60 against
   a null 95 % of 1.92). Reverse direction (HOLDOUT → DESIGN): the best t is 3.33 against a null of 3.47 (p_fw 0.10), and 41 of the 46 HOLDOUT
   survivors are negative on DESIGN. No 2D survivor, so no 3D.
4. **One data-led line points the same way in all three reads: "the crowd is adding longs" (global account long/short ratio up over the last
   hour, glA_chg1h > +0.19 %).** BACKTEST HOLDOUT: +0.57 %/trade (889 trades, CI +0.14 … +0.99, Kelly at the floor +0.03, 5 of 7 half-years
   positive). REAL: +1.10 on 22 setups vs −1.82 on the other 41, and the excluded group holds 15 of the 17 setups that never worked.
   **But it fails the bar.** It is not pre-registered (I found it in the reverse screen). DESIGN is negative (−0.09, p_fw 1.0). On real fills
   one coin makes 57 % of the profit, and Kelly at the floor is below 0. → **OBSERVE candidate only**, with a frozen definition (below).
5. **Real losses split mostly on the entry side:** 44 % of the loss never worked or was stopped and then recovered, 34 % gave back a gain.
   Only 48 % of real setups reached +1 % before the stop. The 11-18 backtest (old exits) said ~80 % reach +1 %, so the current bear
   crash looks worse at entry than the history.
6. **Route B has full coverage (63 / 63 real setups)**, but no book, flow, liquidation or OI variable separates squeezes from dumps (best: cost
   to buy $10k, p 0.026 on 1 of 9 tests, not significant after multiplicity).
7. **SQDUSDT 12-09 / 12-11:** the scout marks 3 of the 4 signals as failing a different EXH rule (24 h volume below $20M twice, volume decay once). The 4th
   was still pending. They would not be sleeve trades under today's EXH rules. The glA line would have kept 3 of them (1 TP, 2 SL, −3.4 %) and
   cut the 12-09 TP (+6.9), so on these 4 the line has the wrong sign.

## Question (operator)
"The No Spot short on its own can be a new sleeve. Analyse winners vs losers in depth and filter out the losers."

## What was already tested vs what is new
| prior study (date) | tested | verdict | re-open trigger fired? |
|---|---|---|---|
| NOSPOT_SLEEVE (11-18) | 10 theory rules × 6 old exits; squeeze W/L over 50 variables | nothing survives HOLDOUT; best AUC 0.43 / 0.57 | no |
| NOSPOT_EXIT (11-18) | 138 exit cells | exit gains equal on random entries | no |
| NOSPOT_HYBRID (11-18) | 166 1D + 1,426 2D W/L; T1 glA ≥ 1 | nothing survives DESIGN; T1 fails its null | no |
| NOSPOT_BTCBEAR (11-18) | 154 BTC-bear switch cells | 0 pass | no |
| NOSPOT_TODAY_EXIT (11-25) | no-spot at today's exit | −0.12 %/trade, HOLDOUT −0.04, no edge | no |
| scout_exh_nospot_630 (forward) | 63 priced real setups | WR 40 %, −0.80; frozen gate KEEP (12-03) | no |

**New in this study:** (A) a winners-vs-losers read of the REAL forward cohort with every entry-time variable rebuilt from public data, plus path labels
and Route B. (B) Theory-first and exhaustive market × coin 2D / 3D at **today's** exit, with a BTC-crash market axis (the DL 724 crash × thin-coin idea).
(C) A real-cohort cross-check of every backtest rule, plus the SQD signals. (D) Route B coverage.

## Theory (frozen before the outcome reads — reports/NOSPOT_SLEEVE2_2026-12-11_PREREG.md, 2026-12-11 20:50 UTC)
P1 squeeze fuel (keep glA ≥ 1 ∧ funding ≥ 0) · P2 leverage unwind (keep OI 1 h ≤ 0) · P3 room left (drop the deepest third below the high) ·
P4 too early (drop the earliest third after the spike) · P5 crash × thin (drop crash ∧ 24 h vol ≤ $48.5M) · P6 liquidity (keep vol ≥ DESIGN median) ·
P7 stop in noise (keep ATR ≥ DESIGN lower tercile) · P8 sellers in control (keep taker buy/sell 1 h < 1; a repeat of the old R5 idea at the new exit).

## Method
- **BACKTEST:** NS0 no-spot rows, 2023-07 → 2026-11, today's EXH exit (TP 7 / SL min(1.5 × ATR, 6) / 24 h), costs and one position per pair exactly as
  the 11-25 study (2,699 trades). DESIGN < 2025-07 (406 trades) · HOLDOUT ≥ 2025-07 (2,293). Cuts at DESIGN terciles of the feature only.
  CIs are window-clustered (15-min windows), and Kelly is computed at the one-sided 95 % Wilson WR floor. The nulls circularly shift the outcome against the features (2,000 shifts for theories,
  500 for 2D, max over the family). BTC state comes from closed daily bars: crash = EMA50 < EMA200 ∧ close ≤ −20 % from the 30-day high, with episodes merged over
  gaps ≤ 3 days.
- **REAL:** the 63 scout-priced setups (real aggTrade at T + 8 s + 0.10 %, fees, funding, today's exit; full size with no depth guard, so this is an upper
  bound). Each is joined to its EXHAUSTION journal row. The journal only carries RSI, RSI prev, hours after the spike and universe, because the engine refuses before it reads klines,
  so every other variable was rebuilt from public Binance data (5m klines, premium, OI, global and top-trader L/S, taker ratio, funding, BTC). Coverage 63 / 63 on all
  39 variables. Path labels use scripts/path_labels.py (+1 % before the setup's own stop). Dedup is one setup per coin per holding period: 63 → 63, because the scout
  already shadows them. Market-window units: 61 windows.

## A — REAL forward cohort (11-23 → 12-10, all inside one BTC bear-crash episode)
| N | coins | days | windows | WR | breakeven WR | avg %/trade | window CI | Kelly@floor | TP / SL | window units (WR · avg) |
|---|---|---|---|---|---|---|---|---|---|---|
| 63 | 29 | 15 | 61 | 39.7 % | 46.0 % | −0.80 | −2.24 … +0.73 | −0.29 | 25 / 38 | 41 % · −0.73 |

**Path decomposition (REAL, sum of % points):**
| group | N | Σ % | share |
|---|---|---|---|
| CAPTURED | 18 | +124.2 | 72 % of gain |
| LEFT_ON_TABLE | 7 | +48.6 | 28 % of gain |
| GAVE_BACK | 13 | −75.3 | 34 % of loss |
| NEVER_WORKED | 9 | −50.3 | 23 % of loss |
| STOPPED_RECOVERED | 8 | −48.1 | 22 % of loss |
| AMBIG (entry minute alone crossed a line) | 8 | −49.6 | 22 % of loss |

48 % reached +1 % before the stop (median reach +3.3 %). The entry side (never worked + stopped then recovered, 44 %) outweighs the exit side (34 %), so the entry is studied first.

**1D (REAL, buckets with N ≥ 10, sign + cohort terciles; 39 variables, all scored):**
| best buckets | N | WR | avg | rest | worst buckets | N | WR | avg | rest |
|---|---|---|---|---|---|---|---|---|---|
| taker buy/sell 1–2 h ago > 1.09 | 21 | 57 % | +1.73 | −2.07 | BTC 24 h middle tercile | 20 | 15 % | −4.06 | +0.71 |
| BTC 4 h > +0.18 % | 21 | 57 % | +1.49 | −1.95 | taker buy/sell last 1 h ≤ 0.99 | 21 | 24 % | −2.91 | +0.25 |
| glA 1 h change > +0.55 % | 21 | 57 % | +1.44 | −1.92 | RSI drop ≤ 8.8 pts | 21 | 24 % | −2.88 | +0.24 |
| premium 1 h ≥ 0 | 45 | 47 % | +0.06 | −2.95 | BTC 4 h ≤ −0.61 % | 21 | 24 % | −2.80 | +0.20 |

**2D (REAL):** 2,616 cells with N ≥ 8 (every variable pair, median / sign splits). Best: vol-decay ≥ 0.97 ∧ glA 1 h change ≥ 0 (12 · 75 % · +3.71).
**Day-block shuffled null over all 2,773 1D + 2D cells: the observed best +3.71 vs the null 95 % +5.72, p_fw 0.93.** At N = 63 this is a screen with no
power. Nothing here is evidence on its own.

## B — BACKTEST (today's exit)
**Theories (frozen):**
| theory | DESIGN N · avg (Δ vs all) | HOLDOUT N · WR · BE · avg (Δ) · CI | Kelly@floor (H) | halves + | p_fw (all / H) | REAL kept vs cut |
|---|---|---|---|---|---|---|
| P1 glA ≥ 1 ∧ funding ≥ 0 | 192 · −0.54 (+0.05) | 1,081 · 46 % · 45 % · +0.14 (+0.18) · −0.22 … +0.50 | −0.02 | 4 / 7 | 0.49 / 0.51 | −0.59 vs −1.08 |
| P2 OI 1 h ≤ 0 | 106 · −1.17 (−0.58) | 777 · 48 % · 46 % · +0.28 (+0.32) · −0.17 … +0.71 | −0.01 | 4 / 7 | 0.26 / 0.12 | −2.07 vs −0.07 ✗ |
| P3 drop deepest third | 271 · −0.68 (−0.09) | 949 · 39 % · 43 % · −0.46 (−0.42) | −0.11 | 0 | 1.0 | −0.69 vs −0.87 |
| P4 drop earliest third | 282 · −0.82 (−0.22) | 1,852 · −0.04 (+0.01) | −0.04 | 1 | 1.0 | −0.53 vs −1.61 |
| P5 drop crash ∧ thin (DL 724) | 406 · −0.59 (0) | 2,214 · −0.02 (+0.03); cut 79 · −0.74 | −0.03 | 2 | 0.99 | −1.09 vs −0.22 ✗ |
| P6 vol ≥ $98.9M | 203 · −0.63 (−0.04) | 956 · −0.12 (−0.08) | −0.07 | 2 | 1.0 | −1.92 vs −0.07 ✗ |
| P7 ATR ≥ 2.39 % | 271 · −0.74 (−0.15) | 2,129 · −0.03 (+0.01) | −0.04 | 3 | 0.99 | 62 of 63 kept |
| P8 taker 1 h < 1 | 146 · −0.55 (+0.04) | 793 · 48 % · 46 % · +0.31 (+0.35) · −0.15 … +0.73 | −0.01 | 4 / 7 | 0.10 / 0.07 | −2.18 vs +0.23 ✗ |

No theory passes. The best two (P2, P8) are DESIGN-negative, their HOLDOUT CI crosses 0, Kelly@floor is < 0, they miss the null, and they flip on REAL.
DL 724's crash × thin idea: the cut cohort is −0.74 on 79 HOLDOUT trades, but the kept side stays ≈ 0 and REAL goes the other way.

**Exhaustive market × coin 2D** (5 BTC variables + crash flag × 43 coin variables × terciles = 2,193 cells):
- DESIGN → HOLDOUT: 252 cells with N ≥ 60. 21 have avg > 0 and **0 have a CI above 0**. Max t 1.60 vs null 95 % 1.92. **No survivor, so no 3D.**
- HOLDOUT → DESIGN (secondary, because DESIGN is small): 1,506 cells with N ≥ 150 and 46 with CI > 0. Max t 3.33 vs null 95 % 3.47 (p_fw 0.10). Only 5 of the 46 are
  positive on DESIGN (N 45–59 each, none with a CI above 0). The theory-led 3D from these 46 (715 cells) is not promoted, because its parents did not beat the null.
- The HOLDOUT survivors repeat two themes: **not in the BTC crash** × (the coin already falling in the last 15 min, or the crowd adding longs).
  The crash state itself is the clearest market fact: **crash 238 trades · −0.70 vs not crash −0.07** (6 episodes, all HOLDOUT). The real cohort is 100 % crash.

## Follow-up (data-led, NOT pre-registered): glA 1 h change > +0.19 % (DESIGN upper tercile)
| read | kept N · WR · BE · avg · CI | rest avg | Kelly@floor | halves + | top pair |
|---|---|---|---|---|---|
| BACKTEST DESIGN | 136 · 43 % · 43 % · −0.09 · −1.03 … +0.85 | −0.85 | −0.13 | 2 / 4 | — |
| BACKTEST HOLDOUT | 889 · 50 % · 45 % · **+0.57 · +0.14 … +0.99** | −0.43 | +0.03 | 3 / 3 | 10 % |
| BACKTEST in crash | 87 · 48 % · 46 % · +0.30 · −0.97 … +1.67 | −1.28 | −0.12 | 1 / 2 | 55 % |
| REAL (all crash) | 22 · 55 % · 46 % · +1.10 · −1.37 … +3.93 | −1.82 | −0.15 | — | 57 % (LOO +0.50) |

1D family null (144 cells): HOLDOUT rank 1, p_fw 0.045. DESIGN rank 13, p_fw 1.0. It survives a 5-min lag on REAL (20 kept · +1.16).
Theory after the fact: the crowd adding longs into the fade is the trapped-long fuel for the dump, while a falling crowd ratio means retail is
already short and the squeeze fuel is building. This fits REAL: the cut group holds 15 of the 17 never-worked / stopped-then-recovered setups.
After a 30–50 % haircut, HOLDOUT ≈ +0.28 … +0.40 %/trade.
**Joint short book (BACKTEST, joint_short_sim machinery as NOSPOT_HYBRID, no depth cap):** EXH + FB + L4 + DIST **1.66 %/day** (max DD −65 %).
+ every no-spot trade → 1.15 %/day (DD −87 %). + the glA line only → 1.74 %/day (HOLDOUT 2.84 → 3.15), but DD −65 → −76 %, and the
added trades book +0.28 in that cost model. After the haircut the gain is ≈ 0. With the depth cap on, the joint book barely trades (0.09 %/day), so that read is not usable.

## C — Cross-checks
- Backtest rules on REAL: see the theory table's last column. 4 of the 8 go the wrong way on REAL. None separates the real winners (25) from the real losers (38) except
  the glA line (keeps 12 of 25 winners, cuts 28 of 38 losers).
- SQDUSDT (by-hand: 19:15 TP +6.9 · 03:15 SL −6.2 · 16:45 SL −4.1 · 17:45 TP +6.9): scout status OUT_VOL24 (24 h vol $8.1M, $15.5M) · pending ·
  OUT_VOL_DECAY (0.56). All 4 are in the crash, so P5 / P6 would cut all 4. The glA line would keep 03:15, 16:45 and 17:45 (net −3.4) and cut 19:15 (+6.9): **wrong way on these 4.**

## D — Route B coverage
63 / 63 real setups (plus the 4 SQD) have recorder minutes in the hour before the signal: book 63, full book 56, trades 63, OI 63, liquidation fields 63.
Winners vs losers over the 15–60 min before the signal (9 variables, permutation p):
| variable | winners median | losers median | AUC (winners higher) | p |
|---|---|---|---|---|
| cost to buy $10k (bps, 49 scored) | 15.8 | 13.8 | 0.68 | 0.026 |
| ask $ / bid $ within 0.5 % | 1.09 | 1.00 | 0.63 | 0.10 |
| full-book ask / bid within 1 % | 1.00 | 0.95 | 0.58 | 0.34 |
| book imbalance 0.5 % | −0.035 | −0.010 | 0.41 | 0.23 |
| taker buy share 15 min | 0.48 | 0.48 | 0.59 | 0.23 |
| short liquidations 60 min $ | 28k | 37k | 0.49 | 0.93 |
| long liquidations 60 min $ | 19k | 24k | 0.47 | 0.73 |
| OI change 15 min % | −0.35 | −0.14 | 0.46 | 0.63 |
| traded $ 15 min | 6.4M | 5.1M | 0.50 | 0.99 |
One of 9 tests is below p 0.05 (Bonferroni 0.23), so there is no squeeze-vs-dump separator. Liquidation flow before entry is identical for squeezes and dumps.

## Blind spots (what could NOT be tested)
- The REAL cohort covers one regime only (all 63 setups are in one BTC bear-crash episode) and 15 days, so non-crash behaviour has no real read.
- The real prices assume full size with no depth guard, so they are an upper bound. No-spot books are thin.
- The 11-18 → 11-23 build sample (35 setups) cannot be priced: the aggTrades window has passed, and the scout refuses a proxy.
- The backtest TODAY cell stores no path flags (worked / recovered), so there is no backtest path decomposition at today's exit. The 11-18 decomposition was at the old exits.
- DESIGN is small (406 trades, 3 of its 4 half-years before 2025), so the forward 2D screen has little power.
- Route B exists from 11-19 only, so it has no backtest. The 5-min L/S, OI and taker series from the public API only reach back 30 days. Market cap and turnover were excluded (look-ahead).
- No spot-side variables exist for these coins (by definition).

## Verdict against the locked bar
| item | glA line (best candidate) | everything else |
|---|---|---|
| HOLDOUT avg > 0 with CI low > 0 | ✓ +0.57 (+0.14) | ✗ |
| Kelly at the WR floor > 0 | ✓ HOLDOUT +0.03 / ✗ REAL −0.15 | ✗ |
| beats family null p_fw < 0.05 | ≈ 0.045 HOLDOUT, post hoc · DESIGN 1.0 | ✗ |
| ≥ 4 half-years positive | ✓ 5 / 7 | ✗ |
| no pair > 30 % of profit | ✓ backtest 10 % / ✗ REAL 57 % | — |
| holds on the REAL cohort | ✓ +1.10 vs −1.82 (22 / 41), ✗ on the 4 SQD | ✗ (4 theories flip) |

**No sleeve candidate. EXH_NO_SPOT stays a block. The DL 630 forward watch keeps its frozen gate.**
**OBSERVE candidate (data-led, alert-only, nothing to build in the engine):** no-spot EXH setups with glA_chg1h > +0.192 % (1 h change of the global
account L/S ratio, read at the signal's 5m close). The proposed frozen gate (operator decides) is read once at ≥ 30 fresh kept setups on ≥ 10 days (and ≥ 1 non-crash day noted):
REOPEN the no-spot study iff the kept avg > 0 with a one-sided 80 % day-block lower bound > 0 AND the kept-minus-cut difference > 0; otherwise RETIRE.

Files: reports/NOSPOT_SLEEVE2_2026-12-11_{PREREG.md, theory, 2d, 2d_rev, 3d_rev, cards_rev, bt_coverage, followup, joint, real_coverage,
real_paths, real_1d, real_2d, real_rules, sqd, routeb, routeb_wl}.csv · scripts/NOSPOT_SLEEVE2_2026-12-11_{fetch, lib, bt, real, followup, joint}.py ·
data: reports/NOSPOT_SLEEVE2_2026-12-11_data/.
