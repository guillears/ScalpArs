# EXH × "are pumps being bought?" — P1 second-leg rate · P2 relief state · P3 pump retrace (2026-12-14)

Research only — no bot / config / service change. Pre-registration: `reports/EXH_PUMP_MARKET_2026-12-14_PREREG.md` (frozen; run exactly).
Script: `scripts/EXH_PUMP_MARKET_2026-12-14.py` · per-row data: `reports/EXH_PUMP_MARKET_2026-12-14_data/` (crosses.csv, spikes_all.csv,
spikes_retrace_all.csv, bt_exh_state.csv, b30_exh_state.csv, daily_state.csv, monthly.csv, summary.csv, run_output.txt).
The observe line EXH_BTC_DD30 of the PREREG is NOT part of this run.

## Verdict (one line each)
- **P1 second-leg rate — REFUTED.** The frozen 50 % cut sits below almost the whole range: 1,670 of 1,672 backtest fills and all 55 B30 fills are in
  "≥ 50 %" (the market-wide second-leg rate is 50–90 %, median 66 %). Every leg fails; the exploratory read of the value itself runs the OTHER way
  (highest quintile +1.50 vs lowest +0.78; HOLDOUT Q5 +2.11) — "pumps re-pumping" has not hurt EXH in two years.
- **P2 relief state — REFUTED as a switch / untestable on history.** 17 backtest fills in 4 episodes (zone +1.73 vs +1.16). In B30 relief fills
  were 30 · 43 % · −0.14 vs 25 · 68 % · +2.46 — in-sample, the regime barely exists in the history (like DD30).
- **P3 pump retrace — REFUTED.** HOLDING + MIXED +1.03 vs FADING +1.28, Δ −0.25 (98.33 % CI −0.96 … +0.47), profitable in every set, no dose
  (HOLDING is the BEST cell, +1.83); ½ size in the zone lowers DCR in every half-year. All 55 B30 fills were FADING → P3 cannot explain the batch.

## Theory (from the PREREG)
EXH shorts a FRENZY coin whose pump runs out of fuel (15m RSI back ≤ 70, decaying volume, spot share falling). Its edge is that no new buyer
rescues a tired futures-led pump — a bet on the market's appetite for pumps. Bleed 11-18 → 12-02: pumps sold, EXH paid; post-capitulation relief
after 12-03 → 12-05 (BTC +7.8 % / +6.6 % days, still 30–37 % under its 30-day high): tired pumps re-pumped (MIRA 12-14) → EXH lost.
Prediction: EXH is WORSE when the market is buying pumps.

## Prior-study check (from the PREREG)
| topic | DL | verdict |
|---|---|---|
| BTC daily states / BTC RSI at entry | 735, 752 | refuted for EXH |
| market breadth | 643 / 650 | BEAR80 armed |
| BTC previous-day return | 752 | refuted |
| BTC ≥ 20 % under 30-day high | 752 | observe candidate (99 · +0.77 vs +1.46); every B30 fill ≥ 20 % → no split |
| pump retrace as a state | DIST 744 (refuted) · HT 755 (opposite) | never for EXH |
| **NEW here** | — | P1 second-leg rate, P2 relief state, P3 pump retrace for EXH |

## Method (as frozen) and stated deviations
- **Spikes:** `B29_DIST_PARITY…/allspk_ext.csv` (10,290 to 12-11 15:35) + **37 spikes 12-11 → 12-14** from the same generator
  (`exh_expand_realis.spikes_one`, the HT re-audit 5m tail `HT_BACKTEST_REAUDIT_2026-12-14_data/k5m_ext` to 12-14 14:15); re-run check on
  11-01 → 12-11: 469 of the old 475 reproduced, 0 extra. P3 retrace for the added spikes = DL 744's `_spike_stats` (imported, unchanged).
- **P1 crosses:** full universe, no sampling — 650 coins, 10,096 FRENZY windows, **43,720 crosses** (43,655 with a complete 24 h follow-up),
  all from local 5m caches (no Binance call was needed). 15m bars = 5m grouped by open // 15 min; RSI = `frenzy_ta_build.rsi`, identical to
  `services/exhaustion.rsi` (max |Δ| 3e-14). Parity: **100 % of the 1,672 backtest EXH fills are one of my crosses** (te = cross-bar close).
  Window = cross-bar close in [spike close, spike close + 72 h]; pre-cross max = the 12 15m bars ending with the cross bar; second leg = a 15m
  high in the next 96 bars above it.
- **P2:** BTC daily from `B29_DIST_PARITY…/btc1d.csv` (< 12-11) + `HT_REGIME…/k1d_all.pkl` (12-11 → 12-13, closed bars).
- **Deviation 1 (half-years):** EXH's span is 2024-06 → 2026-11-16 → five periods (2024 Jun–Dec incl. the 17 June fills, 2025-H1, 2025-H2,
  2026-H1, 2026-H2); leg ④ "≥ 3 / 4" is applied as **≥ 4 / 5**. No verdict depends on it (0 / 5 everywhere).
- **Deviation 2 (P3 zone):** the PREREG predicts "HOLDING / MIXED worse than FADING" → the predicted-bad zone = HOLDING + MIXED; dose = HOLDING
  worst, MIXED between, FADING best.
- **Deviation 3 (P2 dose):** binary, no frozen buckets → leg ⑤ n/a.
- **Cohorts:** backtest = the 1,672 kept fills, net0 (today's TP 7 exit), exit day x0, DESIGN < 2025-07-01 (453) / HOLDOUT (1,219).
  Real = the 68 EXH rows of `B30_TODAY_STACK…/today_stack.csv` (= the 68 EXH fills of the 12-14 17:43 export), 13 blocked by today's filters →
  **55 kept**, net = today's-stack %, entry T = opened_at (UTC).

## Coverage
| variable | backtest scored | B30 scored | per read |
|---|---|---|---|
| P1 | 100 % | 100 % | median 277 crosses (min 27) · B30 min 195 |
| P2 | 100 % | 100 % | — |
| P3 | 100 % | 100 % | median 64 spikes |
Correlations on the backtest (Spearman): P1×P3 +0.04 · P1×P2 −0.10 · P3×P2 −0.03 — three separate reads.

## BATCH first — real B30 EXH fills on today's stack (in-sample, window units; never decisive)
all kept: 55 · 55% · +1.04 on 23 days · 11-18 → 12-05 37 · 65% · +2.24 · 12-06 → 12-14 18 · 33% · -1.41

**P1** (predicted-bad zone: ≥ 50 %) — value range in B30 64.7 … 76.2
| era | zone | N | WR | avg | days | days_pos |
|---|---|---|---|---|---|---|
| 11-18 → 12-05 | ≥ 50 % | 37 | 65% | +2.24 | 15 | 13/15 |
| 12-06 → 12-14 | ≥ 50 % | 18 | 33% | -1.41 | 8 | 3/8 |
| all B30 | ≥ 50 % | 55 | 55% | +1.04 | 23 | 16/23 |


**P2** (predicted-bad zone: RELIEF) — value range in B30 0.0 … 1.0
| era | zone | N | WR | avg | days | days_pos |
|---|---|---|---|---|---|---|
| 11-18 → 12-05 | RELIEF | 17 | 53% | +0.99 | 7 | 5/7 |
| 11-18 → 12-05 | not relief | 20 | 75% | +3.30 | 8 | 8/8 |
| 12-06 → 12-14 | RELIEF | 13 | 31% | -1.62 | 6 | 2/6 |
| 12-06 → 12-14 | not relief | 5 | 40% | -0.86 | 2 | 1/2 |
| all B30 | RELIEF | 30 | 43% | -0.14 | 13 | 7/13 |
| all B30 | not relief | 25 | 68% | +2.46 | 10 | 9/10 |


**P3** (predicted-bad zone: HOLDING, MIXED) — value range in B30 -20.5 … -15.3
| era | zone | N | WR | avg | days | days_pos |
|---|---|---|---|---|---|---|
| 11-18 → 12-05 | FADING | 37 | 65% | +2.24 | 15 | 13/15 |
| 12-06 → 12-14 | FADING | 18 | 33% | -1.41 | 8 | 3/8 |
| all B30 | FADING | 55 | 55% | +1.04 | 23 | 16/23 |

B30 day by day (aggregates per UTC day; P2 = share of fills in RELIEF):
| day | N | avg | P1 | P2 | P3 | btc_up7 | btc_dd30 |
|---|---|---|---|---|---|---|---|
| 11-19 | 2 | +6.93 | +66.33 | +0.00 | -17.75 | +1.74 | -25.73 |
| 11-20 | 2 | +6.93 | +64.76 | +0.00 | -19.86 | +0.95 | -27.00 |
| 11-21 | 3 | +2.21 | +66.03 | +0.00 | -16.20 | +2.11 | -30.14 |
| 11-23 | 1 | +6.93 | +68.42 | +1.00 | -17.53 | +11.08 | -25.28 |
| 11-24 | 1 | +6.93 | +69.88 | +1.00 | -17.53 | +11.09 | -25.28 |
| 11-25 | 2 | -6.20 | +68.93 | +1.00 | -17.10 | +8.48 | -27.03 |
| 11-26 | 2 | +0.36 | +71.43 | +1.00 | -16.06 | +9.62 | -26.26 |
| 11-27 | 3 | -1.03 | +71.82 | +1.00 | -16.19 | +9.83 | -26.12 |
| 11-28 | 5 | +1.82 | +72.86 | +1.00 | -16.38 | +8.65 | -26.92 |
| 11-29 | 2 | +0.36 | +71.25 | +0.00 | -17.05 | +3.64 | -26.91 |
| 11-30 | 4 | +2.15 | +66.85 | +0.00 | -16.99 | +4.76 | -26.12 |
| 12-01 | 1 | +6.93 | +69.93 | +0.00 | -17.16 | +4.07 | -26.61 |
| 12-02 | 2 | +6.93 | +70.53 | +0.00 | -16.87 | +4.21 | -26.51 |
| 12-03 | 4 | +0.36 | +66.64 | +0.00 | -18.77 | +1.85 | -27.45 |
| 12-05 | 3 | +2.88 | +66.29 | +1.00 | -20.48 | +9.08 | -43.78 |
| 12-06 | 2 | +0.36 | +67.64 | +0.00 | -17.70 | +5.55 | -43.62 |
| 12-07 | 2 | -3.84 | +70.64 | +1.00 | -16.27 | +13.74 | -39.11 |
| 12-08 | 1 | -6.20 | +73.85 | +1.00 | -16.28 | +16.17 | -37.78 |
| 12-09 | 3 | +2.64 | +74.39 | +1.00 | -16.30 | +15.96 | -37.40 |
| 12-10 | 1 | +6.93 | +76.20 | +1.00 | -15.59 | +23.55 | -33.16 |
| 12-11 | 3 | -1.78 | +75.92 | +1.00 | -15.46 | +14.97 | -37.27 |
| 12-12 | 3 | -5.57 | +75.90 | +1.00 | -18.06 | +15.06 | -36.73 |
| 12-14 | 3 | -1.68 | +68.64 | +0.00 | -17.11 | +4.28 | -30.47 |

Batch reading: the 12-06 → 12-14 loss (18 · 33 % · −1.41) came with P1 at its batch high (mean 72.8 vs 68.8) and RELIEF on 13 of 18 fills — consistent
with the theory **in-sample**; P3 sat in FADING throughout, so it plays no part. The backtest below is what decides.

## BACKTEST — zone tables, pass legs, before → after
all: 1672 · 52% · +1.16 · DESIGN 453 · 49% · +1.02 · HOLDOUT 1219 · 53% · +1.22

### P1
| set | zone | N | WR | avg | sum | days | episodes |
|---|---|---|---|---|---|---|---|
| DESIGN | ≥ 50 % | 451 | 49% | +1.04 | +467.7 | 202 | 20 |
| DESIGN | 30 … 50 % | 2 | 0% | -3.45 | -6.9 | 2 | 2 |
| DESIGN | < 30 % | 0 | — | — | +0.0 | 0 | 0 |
| HOLDOUT | ≥ 50 % | 1219 | 53% | +1.22 | +1484.9 | 382 | 14 |
| HOLDOUT | 30 … 50 % | 0 | — | — | +0.0 | 0 | 0 |
| HOLDOUT | < 30 % | 0 | — | — | +0.0 | 0 | 0 |
| full | ≥ 50 % | 1670 | 52% | +1.17 | +1952.6 | 584 | 33 |
| full | 30 … 50 % | 2 | 0% | -3.45 | -6.9 | 2 | 2 |
| full | < 30 % | 0 | — | — | +0.0 | 0 | 0 |

**pass legs (predicted-bad zone = ≥ 50 %)**
- leg 1 ✗ zone < 0 & rest > 0 on DESIGN and HOLDOUT: DESIGN zone +1.04 (N 451) vs rest -3.45 (N 2) · HOLDOUT zone +1.22 (N 1219) vs rest +nan (N 0)
- leg 2 ✗ Δ CI below 0 (day-block, 98.33 %): Δ zone − rest +4.62 · 98.33 % CI +3.79 … +5.42
- leg 3 ✗ ≥ 8 episodes, none ≥ 50 % of the zone loss: 33 episodes · zone Σ +1952.6 % · worst losing episode 42% of the losing episodes' loss
- leg 4 ✗ OFF raises DCR and lowers max DD, full + ≥ 4 / 5 half-years: OFF: full ✗ · halves 0 / 5 (need ≥ 4) | ½ size: full ✗ · halves 0 / 5
- leg 5 ✗ dose: ≥ 50 % +1.17 · 30 … 50 % -3.45 · < 30 % +nan (middle between AND the bad end the worst)

before → after (OFF in zone · ½ size in zone), one size X 0.609, DCR %/day · max DD %:
| span | base_DCR | base_maxDD | OFF_DCR | OFF_maxDD | half_DCR | half_maxDD | OFF_better | half_better |
|---|---|---|---|---|---|---|---|---|
| full | +1.18 | -42.29 | -0.00 | -4.16 | +0.62 | -23.27 | ✗ | ✗ |
| 2024 (Jun-Dec) | +0.87 | -23.28 | -0.01 | -1.77 | +0.45 | -11.64 | ✗ | ✗ |
| 2025-H1 | +0.33 | -42.29 | -0.01 | -2.43 | +0.18 | -23.27 | ✗ | ✗ |
| 2025-H2 | +1.40 | -36.81 | +0.00 | +0.00 | +0.75 | -19.46 | ✗ | ✗ |
| 2026-H1 | +1.25 | -19.37 | +0.00 | +0.00 | +0.66 | -9.95 | ✗ | ✗ |
| 2026-H2 | +2.38 | -36.87 | +0.00 | +0.00 | +1.25 | -19.59 | ✗ | ✗ |


### P2
| set | zone | N | WR | avg | sum | days | episodes |
|---|---|---|---|---|---|---|---|
| DESIGN | RELIEF | 1 | 100% | +6.93 | +6.9 | 1 | 1 |
| DESIGN | not relief | 452 | 49% | +1.00 | +453.9 | 202 | 18 |
| HOLDOUT | RELIEF | 16 | 56% | +1.41 | +22.5 | 7 | 3 |
| HOLDOUT | not relief | 1203 | 53% | +1.22 | +1462.4 | 375 | 15 |
| full | RELIEF | 17 | 59% | +1.73 | +29.5 | 8 | 4 |
| full | not relief | 1655 | 52% | +1.16 | +1916.2 | 577 | 32 |

**pass legs (predicted-bad zone = RELIEF)**
- leg 1 ✗ zone < 0 & rest > 0 on DESIGN and HOLDOUT: DESIGN zone +6.93 (N 1) vs rest +1.00 (N 452) · HOLDOUT zone +1.41 (N 16) vs rest +1.22 (N 1203)
- leg 2 ✗ Δ CI below 0 (day-block, 98.33 %): Δ zone − rest +0.58 · 98.33 % CI -4.27 … +5.77
- leg 3 ✗ ≥ 8 episodes, none ≥ 50 % of the zone loss: 4 episodes · no losing episode · zone Σ +29.5 %
- leg 4 ✗ OFF raises DCR and lowers max DD, full + ≥ 4 / 5 half-years: OFF: full ✗ · halves 0 / 5 (need ≥ 4) | ½ size: full ✗ · halves 0 / 5
- leg 5 n/a dose: n/a — binary variable, no frozen buckets

before → after (OFF in zone · ½ size in zone), one size X 0.609, DCR %/day · max DD %:
| span | base_DCR | base_maxDD | OFF_DCR | OFF_maxDD | half_DCR | half_maxDD | OFF_better | half_better |
|---|---|---|---|---|---|---|---|---|
| full | +1.18 | -42.29 | +1.16 | -42.29 | +1.17 | -42.29 | ✗ | ✗ |
| 2024 (Jun-Dec) | +0.87 | -23.28 | +0.85 | -23.28 | +0.86 | -23.28 | ✗ | ✗ |
| 2025-H1 | +0.33 | -42.29 | +0.33 | -42.29 | +0.33 | -42.29 | ✗ | ✗ |
| 2025-H2 | +1.40 | -36.81 | +1.35 | -37.47 | +1.38 | -35.57 | ✗ | ✗ |
| 2026-H1 | +1.25 | -19.37 | +1.24 | -19.37 | +1.25 | -19.37 | ✗ | ✗ |
| 2026-H2 | +2.38 | -36.87 | +2.38 | -36.87 | +2.38 | -36.87 | ✗ | ✗ |


### P3
| set | zone | N | WR | avg | sum | days | episodes |
|---|---|---|---|---|---|---|---|
| DESIGN | HOLDING | 46 | 54% | +1.83 | +84.2 | 25 | 11 |
| DESIGN | MIXED | 343 | 47% | +0.80 | +274.7 | 152 | 20 |
| DESIGN | FADING | 64 | 55% | +1.59 | +101.8 | 30 | 11 |
| HOLDOUT | HOLDING | 0 | — | — | +0.0 | 0 | 0 |
| HOLDOUT | MIXED | 380 | 51% | +1.14 | +432.4 | 130 | 21 |
| HOLDOUT | FADING | 839 | 54% | +1.25 | +1052.5 | 267 | 23 |
| full | HOLDING | 46 | 54% | +1.83 | +84.2 | 25 | 11 |
| full | MIXED | 723 | 49% | +0.98 | +707.1 | 282 | 40 |
| full | FADING | 903 | 54% | +1.28 | +1154.4 | 297 | 34 |

**pass legs (predicted-bad zone = HOLDING + MIXED)**
- leg 1 ✗ zone < 0 & rest > 0 on DESIGN and HOLDOUT: DESIGN zone +0.92 (N 389) vs rest +1.59 (N 64) · HOLDOUT zone +1.14 (N 380) vs rest +1.25 (N 839)
- leg 2 ✗ Δ CI below 0 (day-block, 98.33 %): Δ zone − rest -0.25 · 98.33 % CI -0.96 … +0.47
- leg 3 ✗ ≥ 8 episodes, none ≥ 50 % of the zone loss: 42 episodes · zone Σ +791.3 % · worst losing episode 25% of the losing episodes' loss
- leg 4 ✗ OFF raises DCR and lowers max DD, full + ≥ 4 / 5 half-years: OFF: full ✗ · halves 0 / 5 (need ≥ 4) | ½ size: full ✗ · halves 0 / 5
- leg 5 ✗ dose: HOLDING +1.83 · MIXED +0.98 · FADING +1.28 (middle between AND the bad end the worst)

before → after (OFF in zone · ½ size in zone), one size X 0.609, DCR %/day · max DD %:
| span | base_DCR | base_maxDD | OFF_DCR | OFF_maxDD | half_DCR | half_maxDD | OFF_better | half_better |
|---|---|---|---|---|---|---|---|---|
| full | +1.18 | -42.29 | +0.71 | -36.81 | +0.96 | -36.81 | ✗ | ✗ |
| 2024 (Jun-Dec) | +0.87 | -23.28 | +0.21 | -23.28 | +0.55 | -23.28 | ✗ | ✗ |
| 2025-H1 | +0.33 | -42.29 | +0.06 | -8.38 | +0.22 | -23.27 | ✗ | ✗ |
| 2025-H2 | +1.40 | -36.81 | +0.53 | -36.81 | +0.98 | -36.81 | ✗ | ✗ |
| 2026-H1 | +1.25 | -19.37 | +1.00 | -16.63 | +1.14 | -18.00 | ✗ | ✗ |
| 2026-H2 | +2.38 | -36.87 | +2.20 | -31.01 | +2.30 | -33.60 | ✗ | ✗ |


#### P1 descriptive addendum (EXPLORATORY — not a pre-registered test; never counted toward a verdict)
P1 value distribution on the backtest fills (min · 5 · 25 · 50 · 75 · 95 % · max): 49.6 · 56.9 · 62.8 · 66.1 · 69.1 · 74.6 · 89.5 · B30 fills 64.7 … 76.2 (median 69.9)
DESIGN quintile cuts (outcome-blind): 61.2 / 64.9 / 67.7 / 71.2 %
| set | zone | N | WR | avg | sum | days | episodes |
|---|---|---|---|---|---|---|---|
| DESIGN | Q1 (lowest) | 91 | 44% | +0.56 | +51.1 | 53 | 24 |
| DESIGN | Q2 | 90 | 57% | +1.73 | +155.5 | 60 | 23 |
| DESIGN | Q3 | 91 | 49% | +1.09 | +99.4 | 48 | 26 |
| DESIGN | Q4 | 90 | 49% | +1.05 | +94.4 | 47 | 18 |
| DESIGN | Q5 (highest) | 91 | 46% | +0.66 | +60.4 | 37 | 15 |
| HOLDOUT | Q1 (lowest) | 209 | 50% | +0.87 | +181.5 | 92 | 22 |
| HOLDOUT | Q2 | 284 | 51% | +0.97 | +276.0 | 109 | 37 |
| HOLDOUT | Q3 | 291 | 53% | +1.21 | +352.3 | 126 | 36 |
| HOLDOUT | Q4 | 312 | 54% | +1.33 | +415.3 | 111 | 29 |
| HOLDOUT | Q5 (highest) | 123 | 61% | +2.11 | +259.9 | 49 | 16 |
| full | Q1 (lowest) | 300 | 48% | +0.78 | +232.6 | 145 | 46 |
| full | Q2 | 374 | 52% | +1.15 | +431.5 | 169 | 60 |
| full | Q3 | 382 | 52% | +1.18 | +451.6 | 174 | 61 |
| full | Q4 | 402 | 53% | +1.27 | +509.6 | 158 | 46 |
| full | Q5 (highest) | 214 | 55% | +1.50 | +320.3 | 86 | 31 |

B30 real per backtest quintile: Q2 2 · 100% · +6.93 · Q3 18 · 72% · +2.95 · Q4 14 · 36% · -0.97 · Q5 (highest) 21 · 48% · +0.20
Spearman P1 × net: fill level +0.024 (N 1672) · day level +0.065 (585 days) · DESIGN days +0.022 · HOLDOUT days +0.095
Q5 − rest (day-block 90 % CI, descriptive): +0.38 (-0.32 … +1.13) · Q5 by half-year: 2024-H1 1 · 0% · -3.58 · 2024-H2 54 · 52% · +1.27 · 2025-H1 36 · 39% · -0.13 · 2025-H2 20 · 60% · +2.12 · 2026-H1 15 · 53% · +1.20 · 2026-H2 88 · 62% · +2.27

## Summary
| variable | zone | N_zone | zone_avg | rest_avg | delta_CI | leg1 | leg2 | leg3 | leg4 | leg5 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | ≥ 50 % | 1670 | +1.17 | -3.45 | +4.62 (+3.79 … +5.42) | ✗ | ✗ | ✗ | ✗ | ✗ | REFUTED (zone not worse than the rest) |
| P2 | RELIEF | 17 | +1.73 | +1.16 | +0.58 (-4.27 … +5.77) | ✗ | ✗ | ✗ | ✗ | n/a | REFUTED (zone not worse than the rest) |
| P3 | HOLDING + MIXED | 769 | +1.03 | +1.28 | -0.25 (-0.96 … +0.47) | ✗ | ✗ | ✗ | ✗ | ✗ | worse-but-profitable zone, ½ size does NOT pass → REFUTED as a switch, no size action |


## Month by month (descriptive; P1 / P3 = month mean of the daily 00:00 UTC read; P2 = relief days / days)
| month | bt_N | bt_WR | bt_avg | bt_DCR | real | P1_pct | P2_relief_days | P3 |
|---|---|---|---|---|---|---|---|---|
| 2024-06 | 17 | 53% | +1.91 | +0.64 |  | +64.06 | 0/29 | -11.31 |
| 2024-07 | 19 | 53% | +1.58 | +0.56 |  | +72.02 | 0/31 | -11.70 |
| 2024-08 | 4 | 50% | +1.93 | +0.15 |  | +65.69 | 3/31 | -10.54 |
| 2024-09 | 12 | 42% | +0.93 | +0.20 |  | +62.78 | 0/30 | -8.65 |
| 2024-10 | 26 | 46% | +0.82 | +0.36 |  | +60.67 | 0/31 | -9.64 |
| 2024-11 | 105 | 53% | +1.44 | +2.63 |  | +65.94 | 0/30 | -13.09 |
| 2024-12 | 58 | 52% | +1.37 | +1.45 |  | +71.31 | 0/31 | -14.82 |
| 2025-01 | 18 | 44% | +0.44 | +0.13 |  | +64.68 | 0/31 | -11.60 |
| 2025-02 | 32 | 47% | +0.30 | +0.13 |  | +62.77 | 0/28 | -13.06 |
| 2025-03 | 31 | 58% | +2.10 | +1.23 |  | +61.67 | 0/31 | -14.32 |
| 2025-04 | 53 | 47% | +0.61 | +0.45 |  | +64.91 | 0/30 | -12.93 |
| 2025-05 | 41 | 39% | -0.02 | -0.27 |  | +66.99 | 0/31 | -13.90 |
| 2025-06 | 37 | 43% | +0.37 | +0.19 |  | +65.01 | 0/30 | -12.89 |
| 2025-07 | 106 | 55% | +1.49 | +2.86 |  | +65.58 | 0/31 | -13.71 |
| 2025-08 | 86 | 55% | +1.60 | +2.52 |  | +63.18 | 0/31 | -14.51 |
| 2025-09 | 39 | 54% | +1.32 | +0.99 |  | +63.52 | 0/30 | -15.42 |
| 2025-10 | 66 | 47% | +0.57 | +0.63 |  | +69.82 | 0/31 | -16.57 |
| 2025-11 | 101 | 48% | +0.31 | +0.36 |  | +59.61 | 3/30 | -19.86 |
| 2025-12 | 78 | 47% | +0.82 | +1.03 |  | +60.55 | 0/31 | -15.99 |
| 2026-01 | 98 | 46% | +0.79 | +1.36 |  | +63.32 | 0/31 | -14.17 |
| 2026-02 | 30 | 40% | -0.11 | -0.14 |  | +62.08 | 9/28 | -15.24 |
| 2026-03 | 34 | 50% | +1.11 | +0.65 |  | +63.35 | 0/31 | -15.22 |
| 2026-04 | 38 | 74% | +3.60 | +2.71 |  | +65.03 | 0/30 | -17.28 |
| 2026-05 | 67 | 55% | +1.74 | +2.07 |  | +68.04 | 0/31 | -15.15 |
| 2026-06 | 48 | 52% | +0.92 | +0.78 |  | +67.67 | 0/30 | -17.66 |
| 2026-07 | 91 | 56% | +1.48 | +2.33 |  | +66.20 | 0/31 | -17.08 |
| 2026-08 | 126 | 62% | +2.17 | +5.34 |  | +71.72 | 0/31 | -18.60 |
| 2026-09 | 110 | 48% | +0.43 | +0.57 |  | +67.19 | 0/30 | -15.99 |
| 2026-10 | 73 | 59% | +1.85 | +2.49 |  | +66.89 | 0/31 | -16.55 |
| 2026-11 | 28 | 46% | +0.22 | +0.02 | 27 · 63% · +1.92 | +67.13 | 7/30 | -17.76 |
| 2026-12 | 0 | — |  |  | 28 · 46% · +0.20 | +71.04 | 8/14 | -17.55 |

months with ≥ 5 backtest fills: 29 · Spearman of monthly EXH avg with P1 +0.22 · with P3 -0.04
## What it means
- The theory "EXH loses when the market buys pumps" does **not** hold across two years by any of the three market measures. P1 (the most direct
  measure of re-pumping) is flat-to-opposite: EXH did best when more pumps re-pumped (HOLDOUT Q5 +2.11, 61 %). P3 has no dose.
- The B30 loss after 12-06 lines up with RELIEF and a high P1 **in this batch only**; RELIEF exists 17 times in the history (4 episodes) — the
  same "outside the history" situation as the EXH_BTC_DD30 observe line already registered by the PREREG. Forward fills, not this backtest,
  can settle it; nothing here supports a switch or a size change.
- No bot change. No new observe line proposed from this run (P2's batch split is in-sample; the DD30 line already covers the regime).
