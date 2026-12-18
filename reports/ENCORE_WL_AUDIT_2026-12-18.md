# ENCORE winners vs losers: adversarial audit of the 12-18 null (2026-12-18)

Pre-registration: reports/ENCORE_WL_AUDIT_2026-12-18_PREREG.md. It was written before any number in A–F was computed. It does disclose that it came after the theory null and after the reversed spot / funding / vol_conc signs were seen. Script: scripts/ENCORE_WL_AUDIT_2026-12-18.py (`data` → `dfeat` writes dcuts.json before outcomes → `eval`). Cache: reports/ENCORE_WL_AUDIT_2026-12-18_data/. Data came from data.binance.vision only (1,282 monthly futures 1d files and 170 post-entry 5m metrics days), so 0 fapi weight was used. This is research only: no bot or config change.

## Question
The operator asked: "18 vs 88 and nothing separates winners vs losers? hard to believe!" Is the 12-18 NOTHING a real absence, or did the test fail to look properly? There are four ways it could have been wrong: (A) not enough power, (B) the wrong statistic, (C) too narrow a 2D scope, and (D) missing variables. Two further angles were added: (E) the separation after entry, used as an exit lever, and (F) a model-based sanity check.

## Verdict (one line per section)
| § | What was tested | Result | Verdict |
|---|---|---|---|
| A Power | Could the first test see a 2× giant rate? | **No.** On 2021–24 (45 fills, 6 giants) a perfectly real 2× giant rate is detected 13 % of the time at α 0.05 and 1 % at the family level. Even 6× is only 49 % / 12 %. The original decisive leg (family max-null t ≥ 3.29) had **0 % power at r = 2 and 4 % at r = 6**. The 3.29 bar was inflated by small-group splits (oi_4h 36 / 9, funding 41 / 4, spot 44 / 1); over the 10 balanced variables it is 2.75. The minimum detectable avg-net gap at 80 % power is about 15–19 points (2025, 2021–24) and 29–38 points (2026). | The first null was **uninformative, not a refutation** |
| B Right statistic | Giant rate (z, Fisher) and rank (Mann-Whitney) on the 13 | 0 / 13 pass. Only **oi_4h** has the right giant-rate direction in all three eras: 5/37 vs 2/25 · 9/26 vs 2/18 · 6/36 vs 0/9. Pooled across 151 fills that is 20 % vs 8 % giants (ratio 2.6), single-test Fisher p 0.035 (≈ 0.46 after × 13). Its 2021–24 family p is 0.63 (giant) / 0.94 (rank). | NOTHING (underpowered; oi_4h is the one consistent lead) |
| C Exhaustive 2D | 312 quadrant cells × giant rate and avg net, 1,000 within-year shuffles, top 10 confirmed on 2021–24 | No cell reaches family p ≤ 0.10 on 2025–26 (best 0.25 / 0.74). On 2021–24, 4 of the 10 per statistic keep their sign (chance ≈ 5). Best OOS: taker_red− & oi_4h+ keep, p 0.17 per cell / 0.49 across the 10. | NOTHING |
| D New theory variables | Coin age, distance to ATH / 90-day high, prior ≥ +30 % pump days, 30-day range position (cuts frozen first) | 0 / 5 pass. Most point **against** the "no overhead supply / first discovery" theory. Young coins (≤ 90 d) were 2021–24 −4.7 vs +9.2 with 0 of 6 giants. A first pump (0 prior pumps) was **worse in all 3 eras** (−11.5 · −23.6 · −3.3). Near the 90-day high was worse in all 3 eras. Read in reverse after the fact, these still give 2021–24 t ≤ 0.9, so there is no edge either way. Coin age does not carry the 2026 no-spot effect: no-spot old coins were 2026 21 · +34.3 · 7 giants. | NOTHING; the theory is refuted |
| E Post-entry | 1m path checkpoints; 4 frozen no-progress exits | Winners show themselves early. In 2025–26 at 1 h, open trades > +10 % are 62 % giants (13 fills) and open trades ≤ 0 are 8 % (38). Only 3 of 18 giants were ≤ 0 at 1 h. But fills that are ≤ 0 early **recover on average** (avg final net +1.2 in 2025–26 and +6.7 in 2021–24), so cutting them loses money. All 4 cells fail: 2021–24 Δ −1.2 to −3.6, p ≥ 0.98, and they cut giants (T1_0 keeps 15/18 · 4/6). | NOTHING; time-stop refuted |
| F Model | L2 logistic and depth-2 tree on 18 features, fit 2025–26 → score 2021–24 | In-sample AUC 0.77 / 0.76 drops to **OOS 0.48 / 0.39** (CI 0.24–0.75 / 0.15–0.67, permutation p 0.56 / 0.82). Fitting 2025 → scoring 2026 gives 0.40 / 0.39. | Pure overfit; no out-of-sample skill (the CI includes 0.5) |

## What it means
1. **The operator was right to doubt the wording, not the conclusion.** "Nothing separates" was too strong. The right statement is: *with 6–11 giants per era, no test can see anything smaller than about a 4–6× giant-rate difference, and the first test's family bar could not pass even that.* The absence is an absence of **power**, not proof of no signal.
2. **Every stronger lens still finds nothing that survives out of sample.** That covers the right statistic, the full 2D search, five new theory variables, the post-entry path and a multivariate model. The model is the clearest case: 0.77 in-sample becomes ≈ 0.45 out of sample, which is what pure overfit looks like. The giant label behaves like noise against everything we can measure at entry on these N.
3. **One lead is consistent in direction: OI rising in the 4 h before entry (oi_4h > 0).** Its giant rate was 20 % vs 8 %, the direction held in all three eras, and it keeps 14/18 and 6/6 giants. It fails the family null, and confirming a 2.6× ratio at 80 % power needs about 100 fills per side. At ENCORE's ≈ 4–5 fills a month that is several years, so it cannot be validated on the forward run soon. If the operator wants it tracked, a forward observe line would be his call. It is not a recommendation and not a filter.
4. **The exit lever is on the upside, not the downside.** Losers are not identifiable early (early-negative fills recover on average), so time-stops lose money. The early signal belongs to the winners: > +10 % at 1 h means 62 % giants. A "press the winner" rule (add at +10 % after 1 h) was **not** pre-registered or tested here. It would need its own theory-first pre-registration, and 2021–24 has only 3 such fills.
5. Current rule unchanged: take every qualifying re-buy and let the tail pay. Apply a 30–50 % haircut to every 2025–26 gap above.

## Blind spots (still untested)
Order-book depth and refill · liquidation feed · alt breadth · spot-vs-perp lead (1m spot) · news and social attention · float and unlocks · listing venue type (Alpha / launchpool). The data.binance.vision daily history can include a listing-day wick in the ATH and 90-day high. A renamed symbol's age starts at its new name; there were 0 relists with a gap > 60 d. 2021–24 is concentrated: 19 coins for 45 fills, with TRB 9 and PEOPLE 8.

## Review (caveman, own code)
- look-ahead OK: daily bars are days closed before the entry day, and the entry-day part is 1m bars < ent_t. The pump window ends 3 days before entry, so the current HT / ENCORE episode is excluded. Listing date is public. dcuts.json (13:02 UTC) was written by `dfeat` from features.pkl, which has no outcome columns.
- cohort OK: eval_rows join one_to_one; the E walk parity vs walk.pkl is **0.0000 on 157 rows**; one-per-coin reproduces 106 / 45 and matches all 151.
- E booking OK: the mark is at the close of the bar ending t (funding included), the sale is at the next open, and a line touch earlier wins (same priority as ex()). Giants-kept uses cell net ≥ +30.
- power: the simulation uses a halves split. Real splits are often unbalanced (36 / 9, 41 / 4), which means **even lower** power, so the A table is an upper bound. Bonferroni 0.10 / 13 stands in for the max-null.
- fixed before the report: C's OOS p returned 0.00 for a cell with 0 fills in 2021–24 (nan comparison). It is now nan and fails. That changed no verdict.
- rank test: average ranks, tie-free normal scale (coverage 100 %, so the multiset is fixed within era under permutation). Giant direction uses strict >.
- disclosed: reversed-sign reads in D are after the fact and shown only to close the "maybe the other way" door. The spot × age table is information only. The pooled-151 Fisher p is information (× 13).

---
# Raw output
# ENCORE W/L AUDIT — raw output (PREREG: reports/ENCORE_WL_AUDIT_2026-12-18_PREREG.md)

cohort (theory study eval_rows): 2025 62 fills · 7 giants · 45 coins · 2026 44 fills · 11 giants · 30 coins · 2021-24 45 fills · 6 giants · 19 coins
2021-24 concentration: TRBUSDT 9 fills Σ +128 · PEOPLEUSDT 8 fills Σ +26 · BELUSDT 7 fills Σ +63 · giants by coin {'TRBUSDT': 2, 'BELUSDT': 1, 'MASKUSDT': 1, 'ARPAUSDT': 1, 'PEOPLEUSDT': 1}

## A. POWER — what could the first test see?
Giant-rate ratio r = good-side giant rate ÷ other side's, halves split, era giant total kept; one-sided Fisher; 4,000 sims
| era | N | giants | base rate | r=1.5 α.05 / fam | r=2 | r=3 | r=4 | r=6 |
|---|---|---|---|---|---|---|---|---|
| 2025 | 62 | 7 | 11% | 6% / 1% | 11% / 2% | 24% / 7% | 34% / 12% | 47% / 20% |
| 2026 | 44 | 11 | 25% | 12% / 2% | 24% / 5% | 49% / 17% | 66% / 31% | 83% / 51% |
| 2021-24 | 45 | 6 | 13% | 7% / 0% | 13% / 1% | 25% / 4% | 34% / 6% | 49% / 12% |
| 2025-26 | 106 | 18 | 17% | 17% / 5% | 38% / 13% | 68% / 38% | 85% / 58% | 96% / 82% |

Original decisive leg: Welch t on net clipped +100 must reach the 2021-24 13-variable day-block max-null 90th pct = t ≥ 3.29 (single-test one-sided 90 % ≈ 1.30; the same null over only the 10 variables with ≥ 10 fills per side in 2021-24: 2.75 — the unbalanced splits (spot_share24, oi_4h, funding) give heavy-tailed t in small groups and inflate the family bar)
Simulated: good side giant rate = r × other (era total kept), giant nets drawn from the era's giants, others from its non-giants; power of each leg (4,000 sims)
| r | P(gap>0) 2025 | P(gap>0) 2026 | P(gap>0 ∧ t ≥ crit) 2021-24 | all three (direction + decisive leg; upper bound, ignores w/o-best-3 and giants-kept legs) |
|---|---|---|---|---|
| 1 | 49% | 49% | 0% | 0% |
| 1.5 | 68% | 76% | 0% | 0% |
| 2 | 77% | 89% | 1% | 0% |
| 3 | 89% | 97% | 1% | 1% |
| 4 | 92% | 99% | 2% | 2% |
| 6 | 96% | 100% | 4% | 3% |

Minimum detectable avg-net gap (clipped +100) at 80 % power, halves split, normal approx
| era | N | sd | MDE α 0.05 one-sided | MDE α 0.0077 (13-var family) | observed sd of giants' share |
|---|---|---|---|---|---|
| 2025 | 62 | 23.1 | 14.6 pts | 19.1 pts | giants 7 |
| 2026 | 44 | 38.2 | 28.7 pts | 37.6 pts | giants 11 |
| 2021-24 | 45 | 19.8 | 14.7 pts | 19.2 pts | giants 6 |

## B. RIGHT STATISTIC — the same 13 (frozen cuts / directions) on GIANT RATE and RANK
| var | good | 2025 good G/N vs other G/N | 2026 | 2021-24 | Fisher 1-s p 25 · 26 · 21-24 | giant z·famp 21-24 (decides) · 25-26 | rank: mean-rank gap 25 · 26 · 21-24 | MW z·famp 21-24 · 25-26 | giants kept 25-26 · 21-24 | pooled 151 G rate good vs other · Fisher 1-s p (info; ×13 for the family) | giant PASS | rank PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spot_share24 | > 0 | 3/33 vs 4/29 | 2/18 vs 9/26 | 6/44 vs 0/1 | 0.84 · 0.99 · 0.87 | —·nan · -1.90·1.00 | -0.6 · -0.0 · +5.1 | —·nan · -0.17·1.00 | 5/18 · 6/6 | 11/95 (12%) vs 13/56 (23%) · 0.982 | fail | fail |
| taker24h | > 0.506 | 6/40 vs 1/22 | 2/13 vs 9/31 | 4/34 vs 2/11 | 0.21 · 0.91 · 0.85 | -0.54·1.00 · -0.52·1.00 | +11.6 · -1.7 · -3.0 | -0.66·1.00 · +1.37·0.64 | 8/18 · 4/6 | 12/87 (14%) vs 12/64 (19%) · 0.853 | fail | fail |
| taker_red | > 0.476 | 3/34 vs 4/28 | 3/19 vs 8/25 | 2/20 vs 4/25 | 0.86 · 0.95 · 0.85 | -0.59·1.00 · -1.55·1.00 | +4.2 · +0.8 · +1.4 | +0.34·0.99 · +0.69·0.95 | 6/18 · 2/6 | 8/73 (11%) vs 16/78 (21%) · 0.967 | fail | fail |
| oi_4h | > 0 | 5/37 vs 2/25 | 9/26 vs 2/18 | 6/36 vs 0/9 | 0.41 · 0.08 · 0.24 | +1.32·0.63 · +1.74·0.40 | +2.9 · +11.0 · +3.5 | +0.71·0.94 · +2.44·0.10 | 14/18 · 6/6 | 20/99 (20%) vs 4/52 (8%) · 0.035 | fail | fail |
| oi_vs_px24 | > -16.2 | 2/31 vs 5/31 | 5/22 vs 6/22 | 5/31 vs 1/14 | 0.95 · 0.76 · 0.38 | +0.82·0.93 · -1.03·1.00 | -2.0 · -6.1 · +2.3 | +0.54·0.97 · -1.28·1.00 | 7/18 · 5/6 | 12/84 (14%) vs 12/67 (18%) · 0.797 | fail | fail |
| funding | ≤ 0.01 | 5/47 vs 2/15 | 8/37 vs 3/7 | 6/41 vs 0/4 | 0.78 · 0.95 · 0.55 | +0.82·0.92 · -0.81·1.00 | -2.9 · -0.4 · +7.4 | +1.08·0.80 · -0.54·1.00 | 13/18 · 6/6 | 19/125 (15%) vs 5/26 (19%) · 0.795 | fail | fail |
| vol_conc24 | ≤ 0.131 | 4/26 vs 3/36 | 3/27 vs 8/17 | 2/13 vs 4/32 | 0.32 · 1.00 · 0.57 | +0.26·1.00 · -1.03·1.00 | +4.5 · -9.0 · -3.1 | -0.73·1.00 · -0.83·1.00 | 7/18 · 2/6 | 9/66 (14%) vs 15/85 (18%) · 0.814 | fail | fail |
| buyhrs12 | > 7 | 5/34 vs 2/28 | 5/16 vs 6/28 | 3/29 vs 3/16 | 0.30 · 0.35 · 0.89 | -0.79·1.00 · +0.78·0.94 | +7.7 · +5.2 · -2.2 | -0.55·1.00 · +2.12·0.20 | 10/18 · 3/6 | 13/79 (16%) vs 11/72 (15%) · 0.511 | fail | fail |
| vol24_7d | > 1.33 | 4/37 vs 3/25 | 6/16 vs 5/28 | 5/33 vs 1/12 | 0.71 · 0.14 · 0.49 | +0.59·0.97 · +0.52·0.99 | -1.9 · +8.4 · +2.8 | +0.64·0.95 · +0.92·0.90 | 10/18 · 5/6 | 15/86 (17%) vs 9/65 (14%) · 0.357 | fail | fail |
| vs_vwap24 | ≤ 15.1 | 3/27 vs 4/35 | 5/26 vs 6/18 | 3/25 vs 3/20 | 0.67 · 0.92 · 0.77 | -0.29·1.00 · -0.52·1.00 | +3.5 · -5.0 · +6.4 | +1.62·0.44 · -0.24·1.00 | 8/18 · 3/6 | 11/78 (14%) vs 13/73 (18%) · 0.801 | fail | fail |
| ret60 | ≤ 10.8 | 4/36 vs 3/26 | 4/17 vs 7/27 | 5/32 vs 1/13 | 0.68 · 0.70 · 0.43 | +0.71·0.97 · -0.52·1.00 | -4.9 · -0.8 · +4.3 | +1.00·0.84 · -1.06·1.00 | 8/18 · 5/6 | 13/85 (15%) vs 11/66 (17%) · 0.676 | fail | fail |
| btc24 | > 0 | 5/38 vs 2/24 | 4/21 vs 7/23 | 5/27 vs 1/18 | 0.44 · 0.89 · 0.21 | +1.25·0.70 · -0.53·1.00 | +4.4 · -1.4 · +2.6 | +0.65·0.95 · +0.51·0.98 | 9/18 · 5/6 | 14/86 (16%) vs 10/65 (15%) · 0.533 | fail | fail |
| btc_reg | > 0 | 4/45 vs 3/17 | 5/10 vs 6/34 | 4/32 vs 2/13 | 0.92 · 0.05 · 0.78 | -0.26·1.00 · -0.18·1.00 | -7.6 · +5.0 · -0.6 | -0.15·1.00 · -0.34·1.00 | 9/18 · 4/6 | 13/87 (15%) vs 11/64 (17%) · 0.726 | fail | fail |

giant-rate direction right in all three eras: 1 of 13 · B PASS: none
crit (90th pct of the family max-null, 2021-24): giant z 2.06 · rank z 2.30

## C. EXHAUSTIVE 2D — 78 pairs × 4 quadrants (frozen cuts), cell vs rest; find on 2025-26 (1,000 within-year shuffles), confirm once on 2021-24
cells 312 · scored on 2025-26 (≥ 8 fills) 309

### giant statistic — top 10 cells on 2025-26 (family crit 90 % |stat| ≥ 3.66)
| # | cell | rule | 2025-26 stat · fam p | 2025 cell vs rest (N·avg·G) | 2026 | 2021-24 cell vs rest | 21-24 signed stat · p cell · p top-10 fam | same sign 3 eras (≥5) | giants rule | PASS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | spot_share24− & oi_4h+ | keep cell | +3.26 · 0.25 | 16·+16.7·4 / 46·+2.0·3 | 15·+57.0·7 / 29·+3.0·4 | 0·—·0 / 45·+6.7·6 | +nan · nan · nan | no | 11/18 · 0/6 kept | fail |
| 2 | taker24h− & vol_conc24− | keep cell | +2.76 · 0.65 | 11·-4.0·1 / 51·+7.9·6 | 15·+56.9·8 / 29·+3.0·3 | 5·+2.2·1 / 40·+7.3·5 | +0.47 · 0.52 · 0.97 | no | 9/18 · 1/6 kept | fail |
| 3 | taker_red− & buyhrs12+ | keep cell | +2.72 · 0.69 | 12·+20.6·4 / 50·+2.2·3 | 6·+27.3·3 / 38·+20.5·8 | 16·+5.0·2 / 29·+7.6·4 | -0.12 · 0.72 · 0.99 | no | 7/18 · 2/6 kept | fail |
| 4 | spot_share24− & btc24− | keep cell | +2.55 · 0.84 | 8·+7.0·1 / 54·+5.6·6 | 11·+69.6·6 / 33·+5.3·5 | 1·-5.9·0 / 44·+7.0·6 | -0.40 · 1.00 · 1.00 | no | 7/18 · 0/6 kept | fail |
| 5 | oi_4h− & ret60+ | skip cell | -2.31 · 0.93 | 15·-0.4·0 / 47·+7.8·7 | 6·-9.5·0 / 38·+26.3·11 | 5·+0.8·0 / 40·+7.4·6 | +0.93 · 0.46 · 0.92 | yes | 18/18 · 6/6 kept | fail |
| 6 | taker_red− & oi_4h+ | keep cell | +2.29 · 0.95 | 12·+9.8·2 / 50·+4.8·5 | 13·+51.1·6 / 31·+8.9·5 | 18·+8.3·4 / 27·+5.6·2 | +1.43 · 0.17 · 0.49 | yes | 8/18 · 4/6 kept | fail |
| 7 | spot_share24+ & buyhrs12− | skip cell | -2.25 · 0.96 | 10·-1.3·0 / 52·+7.2·7 | 10·-3.9·0 / 34·+28.8·11 | 15·+9.5·3 / 30·+5.3·3 | -0.93 · 0.92 · 1.00 | no | 18/18 · 3/6 kept | fail |
| 8 | oi_4h+ & funding− | keep cell | +2.20 · 0.98 | 9·+17.0·2 / 53·+3.9·5 | 4·+86.5·3 / 40·+14.9·8 | 3·+2.7·0 / 42·+7.0·6 | -0.70 · 1.00 · 1.00 | no | 5/18 · 0/6 kept | fail |
| 9 | taker24h+ & taker_red+ | skip cell | -2.17 · 0.98 | 27·+6.3·2 / 35·+5.4·5 | 8·-5.1·0 / 36·+27.3·11 | 17·+7.8·2 / 28·+6.0·4 | +0.24 · 0.59 · 0.97 | yes | 16/18 · 4/6 kept | fail |
| 10 | taker24h− & vol_conc24+ | skip cell | -2.13 · 0.99 | 11·-1.8·0 / 51·+7.4·7 | 16·-3.2·1 / 28·+35.5·10 | 6·+13.9·1 / 39·+5.6·5 | -0.26 · 0.83 · 1.00 | no | 17/18 · 5/6 kept | fail |
2025-26 cells with family p ≤ 0.10: 0 · top-10 cells with the same sign on 2021-24: 4 of 10 (chance ≈ 5)

### avg statistic — top 10 cells on 2025-26 (family crit 90 % |stat| ≥ 5.38)
| # | cell | rule | 2025-26 stat · fam p | 2025 cell vs rest (N·avg·G) | 2026 | 2021-24 cell vs rest | 21-24 signed stat · p cell · p top-10 fam | same sign 3 eras (≥5) | giants rule | PASS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | taker_red+ & vs_vwap24+ | skip cell | -3.59 · 0.74 | 11·-3.5·0 / 51·+7.8·7 | 10·-3.1·1 / 34·+28.6·10 | 11·+12.5·2 / 34·+4.8·4 | -1.05 · 0.88 · 1.00 | no | 17/18 · 4/6 kept | fail |
| 2 | spot_share24+ & taker_red+ | skip cell | -3.52 · 0.78 | 18·-3.8·0 / 44·+9.7·7 | 7·-0.5·1 / 37·+25.5·10 | 19·+7.3·2 / 26·+6.2·4 | -0.19 · 0.58 · 1.00 | no | 17/18 · 4/6 kept | fail |
| 3 | oi_4h− & ret60+ | skip cell | -3.36 · 0.84 | 15·-0.4·0 / 47·+7.8·7 | 6·-9.5·0 / 38·+26.3·11 | 5·+0.8·0 / 40·+7.4·6 | +1.08 · 0.27 · 0.83 | yes | 18/18 · 6/6 kept | fail |
| 4 | taker24h− & vol_conc24+ | skip cell | -3.32 · 0.85 | 11·-1.8·0 / 51·+7.4·7 | 16·-3.2·1 / 28·+35.5·10 | 6·+13.9·1 / 39·+5.6·5 | -0.91 · 0.86 · 1.00 | no | 17/18 · 5/6 kept | fail |
| 5 | spot_share24+ & buyhrs12− | skip cell | -3.21 · 0.88 | 10·-1.3·0 / 52·+7.2·7 | 10·-3.9·0 / 34·+28.8·11 | 15·+9.5·3 / 30·+5.3·3 | -0.65 · 0.75 · 1.00 | no | 18/18 · 3/6 kept | fail |
| 6 | spot_share24− & oi_4h+ | keep cell | +3.07 · 0.92 | 16·+16.7·4 / 46·+2.0·3 | 15·+57.0·7 / 29·+3.0·4 | 0·—·0 / 45·+6.7·6 | +nan · nan · nan | no | 11/18 · 0/6 kept | fail |
| 7 | spot_share24+ & oi_vs_px24+ | skip cell | -3.06 · 0.92 | 16·-0.5·1 / 46·+8.0·6 | 6·-6.2·0 / 38·+25.8·11 | 31·+8.4·5 / 14·+3.0·1 | -1.00 · 0.80 · 1.00 | no | 17/18 · 1/6 kept | fail |
| 8 | spot_share24+ & btc24− | skip cell | -2.98 · 0.94 | 16·+0.7·1 / 46·+7.6·6 | 12·-4.7·1 / 32·+31.2·10 | 17·+4.0·1 / 28·+8.3·5 | +0.76 · 0.26 · 0.92 | yes | 16/18 · 5/6 kept | fail |
| 9 | oi_4h− & buyhrs12− | skip cell | -2.75 · 0.98 | 16·-6.0·0 / 46·+9.9·7 | 12·+3.4·2 / 32·+28.1·9 | 4·-0.9·0 / 41·+7.4·6 | +1.45 · 0.23 · 0.69 | no | 16/18 · 6/6 kept | fail |
| 10 | spot_share24+ & vol24_7d− | skip cell | -2.74 · 0.98 | 11·+3.4·1 / 51·+6.3·6 | 9·-7.5·0 / 35·+28.8·11 | 11·+2.6·1 / 34·+8.0·5 | +1.00 · 0.21 · 0.85 | yes | 17/18 · 5/6 kept | fail |
2025-26 cells with family p ≤ 0.10: 0 · top-10 cells with the same sign on 2021-24: 4 of 10 (chance ≈ 5)

C PASS: none

## D. NEW THEORY VARIABLES (no overhead supply / first discovery) — cuts frozen in dcuts.json before outcomes 2026-12-18T13:02
cuts: age_d 90 (round cut (25 good / 81 other in 2025-26)) · d_ath -10 (round cut (15 good / 91 other in 2025-26)) · d_90 -10 (round cut (31 good / 75 other in 2025-26)) · pumps30 0 (round cut (24 good / 82 other in 2025-26)) · rpos30 0.8 (round cut (47 good / 59 other in 2025-26))
coverage: age_d 100%/100% · d_ath 100%/100% · d_90 100%/100% · pumps30 100%/100% · rpos30 100%/100% · relisted symbols (gap > 60 d): 0
medians 2025-26 / 2021-24: age_d 281 / 582 · d_ath -70 / -78.8 · d_90 -30.8 / -12 · pumps30 2 / 0 · rpos30 0.763 / 0.944
| var | good side | 2025 good N·avg·G / other | 2026 | 2021-24 | avg gap 25 · 26 · 21-24 | w/o best 3 25-26 · 21-24 | t·famp 21-24 · 25-26 | giant z·famp 21-24 · 25-26 | giants kept | avg PASS | giant PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| age_d | ≤ 90 | 19·+4.4·2 / 43·+6.4·5 | 6·+31.9·2 / 38·+19.7·9 | 8·-4.7·0 / 37·+9.2·6 | -2.0 · +12.1 · -13.9 | -3.2 · -9.6 | -3.46·1.00 · -0.11·0.94 | -1.22·1.00 · -0.15·0.97 | 4/18 · 0/6 | fail | fail |
| d_ath | ≥ -10 | 12·+8.8·1 / 50·+5.1·6 | 3·+1.3·0 / 41·+22.9·11 | 8·+0.8·0 / 37·+8.0·6 | +3.8 · — · -7.2 | +0.5 · -2.8 | -1.38·1.00 · -0.46·0.98 | -1.22·1.00 · -1.15·1.00 | 1/18 · 0/6 | fail | fail |
| d_90 | ≥ -10 | 24·+4.0·1 / 38·+6.9·6 | 7·+2.1·1 / 37·+25.0·10 | 20·+3.8·1 / 25·+9.0·5 | -2.9 · -22.9 · -5.2 | -4.7 · -2.8 | -0.91·0.99 · -1.57·1.00 | -1.47·1.00 · -1.86·1.00 | 2/18 · 1/6 | fail | fail |
| pumps30 | ≤ 0 | 13·-3.3·0 / 49·+8.2·7 | 11·+3.7·2 / 33·+27.3·9 | 23·+5.1·3 / 22·+8.4·3 | -11.5 · -23.6 · -3.3 | -9.1 · -0.4 | -0.55·0.98 · -2.06·1.00 | -0.06·0.89 · -1.28·1.00 | 2/18 · 3/6 | fail | fail |
| rpos30 | ≥ 0.8 | 36·+4.9·3 / 26·+7.1·4 | 11·+2.4·2 / 33·+27.7·9 | 31·+6.4·4 / 14·+7.3·2 | -2.2 · -25.4 · -0.8 | -4.8 · +7.1 | -0.11·0.91 · -1.62·1.00 | -0.13·0.97 · -1.55·1.00 | 5/18 · 4/6 | fail | fail |

D PASS: none

Spot × coin age (age ≤ cut = young) — N · avg net · giants (information; spot already seen)
| era | spot & young | spot & old | no-spot & young | no-spot & old |
|---|---|---|---|---|
| 2025 | 6 · +7.6 · 1 | 27 · +3.6 · 2 | 13 · +3.0 · 1 | 16 · +11.1 · 3 |
| 2026 | 1 · -2.5 · 0 | 17 · +1.7 · 2 | 5 · +38.7 · 2 | 21 · +34.3 · 7 |
| 2021-24 | 7 · -4.6 · 0 | 37 · +9.2 · 6 | 1 · -5.9 · 0 | 0 · — · 0 |

Entry hour UTC (information only) — N · avg net · giants
| era | 00-06 | 06-12 | 12-18 | 18-24 |
|---|---|---|---|---|
| 2025-26 | 21 · +14.9 · 6 | 27 · +21.6 · 7 | 34 · +6.1 · 2 | 24 · +8.2 · 3 |
| 2021-24 | 10 · +7.1 · 2 | 8 · +7.1 · 1 | 17 · +8.9 · 3 | 10 · +2.3 · 0 |

## E. POST-ENTRY EARLY SEPARATION + the frozen no-progress exit family
walk parity TODAY vs walk.pkl: max |Δ| 0.0000 on 157 rows (gate < 0.01)
today's one-per-coin set: 2025-26 106 · 2021-24 45 · matches the audit cohort 151 / 151

Checkpoints: net at t (mark at the close, still-open trades) → giant share · N · avg final net
| era | t | closed by t: N · giants | open & net ≤ 0 | open & net > 0 | open & > +5 | open & > +10 | giants' median net at t | losers' median net at t | OI Δ since entry: giants · losers (median %) |
|---|---|---|---|---|---|---|---|---|---|
| 2025-26 | 30 min | 8 · 0 | 45 · 4% G · -1.1 | 53 · 30% G · +26.6 | 16 · 50% G · +48.2 | 11 · 64% G · +67.2 | +2.7 | -1.5 | -0.0 · -0.4 |
| 2025-26 | 60 min | 17 · 1 | 38 · 8% G · +1.2 | 51 · 27% G · +26.2 | 25 · 40% G · +42.4 | 13 · 62% G · +61.0 | +11.7 | -1.9 | +0.8 · -0.4 |
| 2025-26 | 120 min | 22 · 2 | 32 · 6% G · -1.9 | 52 · 27% G · +27.2 | 28 · 39% G · +40.0 | 16 · 56% G · +61.1 | +18.1 | -1.5 | +3.9 · -0.3 |
| 2025-26 | 240 min | 35 · 2 | 19 · 5% G · -1.0 | 52 · 29% G · +28.2 | 34 · 41% G · +43.4 | 23 · 52% G · +56.4 | +20.0 | -2.1 | +4.6 · -0.5 |
| 2021-24 | 30 min | 3 · 0 | 19 · 16% G · +9.4 | 23 · 13% G · +5.2 | 7 · 29% G · +11.0 | 1 · 0% G · -2.7 | -0.0 | +0.5 | +2.5 · +0.9 |
| 2021-24 | 60 min | 4 · 0 | 15 · 13% G · +6.7 | 26 · 15% G · +7.7 | 7 · 29% G · +14.7 | 3 · 67% G · +33.0 | +3.0 | +0.9 | +2.6 · +1.4 |
| 2021-24 | 120 min | 5 · 0 | 16 · 6% G · +6.3 | 24 · 21% G · +8.7 | 10 · 20% G · +10.8 | 5 · 40% G · +26.6 | +3.7 | +0.1 | +6.2 · +1.6 |
| 2021-24 | 240 min | 9 · 0 | 10 · 0% G · +2.3 | 26 · 23% G · +12.4 | 16 · 25% G · +12.2 | 8 · 25% G · +19.4 | +8.1 | -2.4 | +8.2 · +0.6 |
giants with net ≤ 0 at 1 h / 2 h / 4 h: 2025-26 3 / 2 / 1 of 18 · 2021-24 2 / 1 / 0 of 6

Exit cells (paired Δ = cell − today, winsorised ± 100, on today's set); OOS p = 2021-24 day-bootstrap STUDENTISED max-null over the 4 cells (4,000)
| cell | 2025 Δ | 2026 Δ | 2021-24 Δ | w/o best 3 Δ 25-26 · 21-24 | OOS p | fires 25-26 · 21-24 | fired fills that were today's losers | giants ≥ +30 kept 25-26 · 21-24 | PASS |
|---|---|---|---|---|---|---|---|---|---|
| T1_0 | -3.47 | +1.17 | -3.06 | -1.83 · -3.86 | 0.990 | 38 · 15 | 36 of 53 | 15/18 · 4/6 | fail |
| T2_0 | -0.96 | +0.79 | -3.35 | -0.49 · -4.17 | 0.993 | 32 · 16 | 33 of 48 | 16/18 · 5/6 | fail |
| T2_m3 | -0.57 | +0.38 | -3.59 | -0.37 · -4.24 | 0.997 | 13 · 9 | 14 of 22 | 17/18 · 5/6 | fail |
| T4_0 | -1.01 | +0.52 | -1.18 | -0.64 · -1.68 | 0.978 | 19 · 10 | 19 of 29 | 17/18 · 6/6 | fail |

Risk view (each cell's OWN one-per-coin set; 0.5 × 5×; information)
| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|---|
| TODAY | 2025-26 | 106 | 37% | +12.27 | +6.88 | +0.774 | -39.4 | -12.3 |
| TODAY | 2021-24 | 45 | 51% | +6.69 | +3.03 | +0.144 | -26.7 | -6.2 |
| T1_0 | 2025-26 | 109 | 27% | +10.16 | +4.86 | +0.625 | -40.2 | -12.3 |
| T1_0 | 2021-24 | 45 | 36% | +3.63 | +0.34 | +0.077 | -21.4 | -6.2 |
| T2_0 | 2025-26 | 108 | 30% | +11.64 | +6.33 | +0.752 | -32.8 | -12.3 |
| T2_0 | 2021-24 | 45 | 33% | +3.34 | +0.02 | +0.068 | -18.7 | -6.2 |
| T2_m3 | 2025-26 | 107 | 35% | +11.89 | +6.54 | +0.756 | -35.7 | -12.3 |
| T2_m3 | 2021-24 | 45 | 38% | +3.10 | -0.23 | +0.061 | -26.7 | -6.2 |
| T4_0 | 2025-26 | 108 | 31% | +11.50 | +6.19 | +0.731 | -35.6 | -12.3 |
| T4_0 | 2021-24 | 45 | 42% | +5.51 | +1.77 | +0.117 | -19.1 | -6.2 |

E PASS: none

## F. ERA-BLOCKED MODEL — fit 2025-26 → score 2021-24 (target GIANT)
features 18: spot_share24, taker24h, taker_red, oi_4h, oi_vs_px24, funding, vol_conc24, buyhrs12, vol24_7d, vs_vwap24, ret60, btc24, btc_reg, age_l, d_ath, d_90, pumps30, rpos30 · L2 logistic λ 1 · depth-2 tree (≥ 8 per leaf): btc_reg ≤ 5.08 → [spot_share24 split · leaf G 31% / 5%] | [vol24_7d split · leaf G 0% / 20%]
logistic top weights (std units): spot_share24 -0.69 · oi_vs_px24 -0.68 · taker_red -0.51 · ret60 -0.44 · oi_4h +0.43 · rpos30 -0.39
| model | in-sample AUC 2025-26 | OOS AUC 2021-24 | 95 % bootstrap CI | permutation p (2,000) | fit 2025 → 2026 AUC |
|---|---|---|---|---|---|
| logistic | 0.77 | 0.48 | 0.24 – 0.75 | 0.557 | 0.40 |
| tree d2 | 0.76 | 0.39 | 0.15 – 0.67 | 0.817 | 0.39 |
(2021-24 has 6 giants of 45: the CI is wide by construction)
