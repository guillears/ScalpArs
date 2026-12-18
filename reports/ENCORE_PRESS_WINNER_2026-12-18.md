# ENCORE "press the winner": add a second ticket to an early-strong re-buy (2026-12-18)

Pre-registration: reports/ENCORE_PRESS_WINNER_2026-12-18_PREREG.md, saved before any cell result. It discloses that the +10 % / 1 h checkpoint was seen on 2025–26 in the W/L audit. Script: scripts/ENCORE_PRESS_WINNER_2026-12-18.py. Cache and raw output: reports/ENCORE_PRESS_WINNER_2026-12-18_data/ (raw_output.md). Data: the ENCORE_CRASH 1m and funding caches, 0 fapi weight. The only exception is the 5 real fills (about 30 kline calls, weight-checked). This is research only: no bot or config change.

## Question
The audit (ENCORE_WL_AUDIT §E) found that a 2025–26 re-buy more than +10 % up at 1 h became a giant (net ≥ +30) 62 % of the time (13 fills), against 8 % for fills ≤ 0 (38). Does ADDING one more ticket to such a trade earn money out of sample? It has to earn more than an add at a random time, and more than simply a bigger base size.

## Prior studies (grep DECISION_LOG + reports: pyramid / add-on / scale-in / add leg)
| DL / file | What was tested | Verdict |
|---|---|---|
| DL 313 (AVERAGE_DOWN 10-19) | Adding to LOSERS, all sleeves (WILLY AD1 = 1× add at −2) | No sleeve earns it; WILLY AD1 observe-only |
| FRENZY_REALFILLS_EXIT_RUNNER 10-19 Part C | FRENZY scale-in starter before the main leg | LODO −0.77 %/fill, refuted |
| ML_PYRAMID_2026-11-11_rows.csv | Momentum-long add at +0.5 / +0.75 | Rows file only; no DL entry or verdict found |
| DL 324 | Manual "➕ Add to an open position" button | Execution feature, no evidence |
| DL 668 / 677 / 680 / 681 / 689 / 776 / 777 / 778 | ENCORE / HT_ENCORE re-ENTRY, LOW line, locks, buyers-fade, exit searches | None of them added to an OPEN ENCORE trade |
**New:** a pyramid add on a winning open ENCORE trade, which has never been tested with a verdict on any sleeve. This is not half-selling, which the operator dislikes: every exit stays whole for each leg.

## Theory (written first)
- **For:** early strength means the second leg is real, because demand has absorbed the HT sellers and late shorts are being forced out. Adding at that point raises exposure exactly where the right tail lives.
- **Against:** +10 % at 1 h is often the squeeze top (INIT 12-18). The add enters at a worse price, and its own −10 stop sits inside a 5 × ATR trail that is often 20–30 % wide. Round trips that the base survives would turn into −10 losses on the add.
- **Predictions for "for":** the add leg alone is positive in every era, it beats a random-time add, and it beats a bigger base.

## Method
- **Cohort:** the audit's crash-guarded set, ≥ $130M, R ≥ 1, CHURN skip, MARKET_CRASH removed, one-per-coin. **N = 2025–26 106 · 2021–24 45.**
- **Exits:** today's exit (−10 net stop, 5 × ATR(1h) trail on the running best, buyers-fade armed at +30, 120 h).
- **Cells:** A1_10 (60 min, ≥ +10), A2_10 (120 min, ≥ +10), A1_5 (60 min, ≥ +5), A30_10 (30 min, ≥ +10).
- **Checkpoint mark:** the close of the bar ending AT the checkpoint, including sale fees and funding. The trade must have had no line touch and no fade signal on any bar up to that point.
- **Add leg:** fills at the next 1m open × 1.001, with 1 × the base notional. It exits on the shared trail line, the same fade signal and the same 120 h, or on its OWN −10 net stop, whichever comes first. It pays taker fees on both sides plus real funding.
- **Δ/trade:** the add leg averaged over all of the era's trades (0 when the add did not fire), winsorised at ± 100.
- **Controls:** (i) RANDOM-ADD: 1,000 draws, each adding at a random minute between 30 and 120 on the same trades regardless of P&L. (ii) BIGGER BASE: every trade sized at k = 1 + fires / N. %/day and max DD are measured at 0.5 × 5× (XSIZE 0.609), with each leg booked on its own exit day.
- **Second OOS set (frozen in the PREREG):** ENCORE_LOW ($80–130M), with the same rule and code.

**Parity:**
- Today's exit re-walked vs walk.pkl: **max |Δ| 0.0000 on 157 rows**.
- LOW vs ENCORE_EXIT run() cvd_div@30: **0.0000 on 179 rows**.
- The audit's checkpoint count is reproduced (13 / 13).
- %/day and max DD match SE.path (+0.774 / −39.4).

## Results: ≥ $130M (add avg = per fire, % of its own notional; Δ = per trade over the era)
| cell | era | fires | add WR | add avg | add w/o best 3 | own −10 stops | fires on giants | Δ/trade (2025 · 2026) | Δ w/o best 3 | %/day combined vs today | max DD combined vs today | bigger base %/day · DD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_10 | 2025-26 | 13 | 38 % | +14.3 | −3.0 | 7 | 8 | +1.30 · +1.40 | −0.29 | +0.827 vs +0.774 | −49.7 vs −39.4 | +0.834 · −43.1 |
| A1_10 | 2021-24 | **3** | 67 % | +19.6 | — | 1 | 2 | +1.30 | −0.24 | +0.166 vs +0.144 | −31.2 vs −26.7 | +0.152 · −28.3 |
| A2_10 | 2025-26 | 16 | 25 % | +8.7 | −7.1 | 12 | 9 | −0.29 · +2.96 | −0.90 | +0.775 | −43.1 | +0.847 · −44.0 |
| A2_10 | 2021-24 | **5** | 40 % | +1.0 | −10.1 | 3 | 2 | +0.11 | −0.72 | +0.142 | −26.7 | +0.157 · −29.3 |
| A1_5 | 2025-26 | 25 | 36 % | +13.9 | −0.5 | 15 | 10 | +1.04 · +4.41 | −0.10 | +0.862 | −49.7 | +0.884 · −46.4 |
| A1_5 | 2021-24 | **7** | 57 % | +6.7 | −6.8 | 3 | 2 | +1.03 | −0.64 | +0.158 | −31.2 | +0.163 · −30.3 |
| A30_10 | 2025-26 | 11 | 73 % | +42.3 | +11.0 | 3 | 7 | +0.98 · +6.55 | +0.86 | +0.943 | −43.1 | +0.825 · −42.6 |
| A30_10 | 2021-24 | **1** | 0 % | −10.1 | — | 1 | 0 | −0.22 | −0.24 | +0.138 | −31.2 | +0.147 · −27.2 |

The 2021–24 day-bootstrap studentised max-null p over the 4 cells: A1_10 0.20 · A2_10 0.74 · A1_5 0.53 · A30_10 1.00.

Concentration: in 2025–26 every cell's add Σ except A30_10's is carried by its best 3 adds (A30_10 keeps +11.0 without its best 3, but 10 of its 11 fires are in 2026). A1_10: top 3 = +215 of a +186 Σ (BR, ZEREBRO, TNSR). A1_5: top 3 = +357 of a +346 Σ. A30_10: 10 of its 11 fires are in 2026.

Anatomy (2025–26; 2021–24 in brackets): on today's giants the add earns +23 to +70 per fire (+12). On non-giants it loses about −7 to −10 per fire (−4) (mostly its own −10 stop: 7 of 13 A1_10 adds and 12 of 16 A2_10 adds). This is the counter-theory's mechanism: the add's −10 stop sits inside the wide trail.

## Controls
| set | RANDOM-ADD per-fire avg: median · 90th pct | cells above the 90th pct | BIGGER BASE |
|---|---|---|---|
| 2025-26 ≥ $130M | +7.76 · +9.25 (fires/draw 89) | A1_10, A1_5, A30_10 (A2_10 no) | Bigger base beats A1_10 / A2_10 / A1_5 on %/day. A30_10 beats it on %/day (+0.943 vs +0.825) but fails on max DD (−43.1 vs −42.6) → no cell beats it on both |
| 2021-24 ≥ $130M | +5.82 · +6.46 | none testable (all < 8 fires) | No cell beats it on both measures |
A random add already earns +7.8 per add in 2025–26, because the base trade is strongly positive. Most of what an add earns there is "more size in a good era", not selection.

## ENCORE_LOW ($80–130M), the pre-registered second OOS set
- Of 179 LOW rows, the live rule keeps **32 in 2025–26 and 0 in 2021–24**. In 2021–24, R ≥ 1 (24 h volume ≥ market cap) removes all but 1 row, and CHURN / crash removes that one. So the LOW 2021–24 era is empty, which makes it NOT TESTABLE.
- LOW 2025–26: today's exit averages −0.41 per trade (%/day −0.037, max DD −63). Adds fire 3 / 4 / 8 / 3 times with Δ/trade +0.20 / −0.41 / −0.02 / +0.53. The only cell with ≥ 8 fires is A1_5: add avg −0.07, w/o best 3 −9.1.
- **Pooled unseen fallback** (2021–24 ≥ $130M ∪ LOW 2025–26, N 77): fires 6 / 9 / 15 / 4. Add avg +10.8 / −0.9 / +3.1 / +1.7. Every cell is negative without its best 3. p is 0.30 / 0.85 / 0.47 / 0.69, and no cell beats the random-add 90th pct (+3.28) with ≥ 8 fires → **no observe candidate**.

## Real ENCORE fills (5, information only)
| pair | booked | today walk | net at 30 / 60 / 120 min | adds fired |
|---|---|---|---|---|
| RIVER 12-02 | +6.0 | +50.5 (fade; trade was before DL 689) | −1.2 / −0.0 / +3.7 | none |
| EVAA 12-03 | −9.7 | −10.1 | −4.7 / −1.6 / −5.3 | none |
| RIVER 12-04 | −10.7 | −10.1 | +1.5 / +1.9 / +1.8 | none |
| STRK 12-08 | −10.2 | −10.1 | −7.2 / −1.4 / +0.8 | none |
| INIT 12-17 | +2.4 | +2.5 | −0.8 / +4.4 / +3.4 | none |
No real fill reached any checkpoint threshold, so no cell would have changed anything so far.

## Verdict: NO CHANGE (all 4 cells NOT TESTABLE; the fallback read fails)
- Pre-registered gate 6: 2021–24 has 3 / 5 / 7 / 1 fires, all < 8 → every cell is **NOT TESTABLE**. The ENCORE_LOW 2021–24 era is empty.
- Even ignoring testability, no cell would pass:
  - Every cell is negative without its best 3 in 2021–24.
  - The 2021–24 p values are 0.20–1.00.
  - No cell beats the bigger-base control on both %/day and max DD.
  - The pooled unseen fallback finds no candidate.
- The audit's 62 % giant rate is real in-sample (8 of 13 A1_10 fires were on giants). But the add pays only through 2–3 giants per era, and its own −10 stop loses on most of the rest.

## What it means
1. "Press the winner" is a bigger bet on the same giants. It is not a new edge. In 2025–26 adding more size anywhere earns money (random add +7.8 per add), and the selected adds only win through their best 3 trades.
2. The counter-theory's mechanism shows up in the data: 7 of 13 A1_10 adds and 12 of 16 A2_10 adds left on their own −10 stop.
3. A30_10 (+10 at 30 min) looks strongest in-sample: 73 % WR, +11.0 without its best 3, best %/day. But 10 of its 11 fires are 2026, 2021–24 has a single fire (a −10), and LOW has 3 fires. That is far too thin to deserve a line. If the operator wants it watched, it would be a pure forward observe at about 0.5 fires a month. That is the operator's call, and it is not recommended.
4. The base sizing (0.5 × 5× when this ran; 0.75 × 5× since DL 783 the same day — a bigger step, 1.5 × the base, than the control's k 1.10–1.24) already carries the giants. Doubling at the checkpoint raises 2025–26 max DD from −39 % to −43…−50 % for no out-of-sample gain.
5. Re-open trigger: ≥ 8 fires of a frozen cell on unseen data, e.g. a third year of ENCORE history or forward fills.

## Caveman self-review
- **Look-ahead: OK.** The decision uses the close of bar tm − 1 (the bar ending AT the checkpoint). "Open" means no line touch and no fade signal on bars ≤ tm − 1, and the add fills at the open of bar tm. The checkpoint count matches the audit (13).
- **Leg stop: OK.** The add stop uses hs_add = E_add × (90.05 / 99.95), the same formula as the base, so it books −10.09 at the touch. The add's line is max(trade line, own stop), so the add can never outlive the base and one-per-coin occupancy is unchanged. Funding is counted from the add minute.
- **Parity: OK.** Both universes show 0.0000. The path function matches SE.path.
- **Disclosed:**
  - In-sample: 2025–26 (the checkpoint was seen there).
  - LOW 2025–26 is the same calendar period (different coins).
  - Fallback pool: as frozen, it unions three sets, one of them empty. It uses day blocks, and N = 77 with only 4–15 fires per cell.
  - Gate 6 makes every cell untestable.
- **Data choices:** the bigger-base control compares %/day and max DD at XSIZE, each leg booked on its own exit day. Add avg is raw; Δ is winsorised at ± 100, as in the exit search.
- **Fixed during the run:** none needed.
- **Not checked:** the order book at the add (an add doubles the size on a coin that is already squeezing, so slippage is likely worse than the modelled 0.1 %). This would only make the result worse.

---
# ENCORE press-the-winner — raw output (PREREG: reports/ENCORE_PRESS_WINNER_2026-12-18_PREREG.md)

PARITY ≥ $130M: today's exit re-walked (walk3) vs ENCORE_EXIT_SEARCH walk.pkl TODAY: max |Δ| 0.0000 on 157 rows (gate < 0.01)
PARITY LOW: walk3 today's exit vs ENCORE_EXIT_2026-12-01 run() cvd_div@30: max |Δ| 0.0000 on 179 rows (gate < 0.01) · rows without data / q < 1500 skipped: 0
LOW rows 179 → R ≥ 1 ∧ CHURN skip (23 removed) ∧ MARKET_CRASH removed (2) → 32
today's one-per-coin set ≥ $130M (crash-guarded): 2025-26 106 · 2021-24 45 (expected 106 / 45)
ENCORE_LOW one-per-coin set: 2025-26 32 · 2021-24 0
checkpoint sanity (audit §E: 2025-26 open & > +10 at 60 min = 13): audit definition 13 · this study (no exit decided on bars ≤ 59, ≥ +10) 13
path sanity 2025-26 today: SE.path %/day +0.774 · max DD -39.4 vs dpath +0.774 · -39.4

## Per-cell tables (add leg = % of its own notional = % of the base ticket; Δ/trade = add leg averaged over ALL the era's trades, 0 when no add, winsorised ± 100)

### 2025-26 · ≥ $130M — N 106 trades · today: avg +12.27 · %/day +0.774 · max DD -39.4 · worst day -12.3 · giants (≥ +30) 18
RANDOM-ADD (1,000 draws, minute ∈ [30,120], no P&L condition): fires/draw median 89 · add-leg avg per fire median +7.76 · 90th pct +9.25 · Δ/trade 90th pct +6.14
| cell | fires | add WR | add avg | add w/o best 3 | own −10 stops | fires on giants · add Σ on them | Δ/trade (25 · 26 or era) | Δ w/o best 3 | combined %/day | combined max DD | bigger-base k · %/day · max DD | random-add 90th pct (per fire) | beats random | beats bigger base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_10 | 13 | 38% | +14.29 | -2.96 | 7 | 8 · +234.8 | +1.30 · +1.40 | -0.29 | +0.827 | -49.7 | 1.12 · +0.834 · -43.1 | +9.25 | yes | no |
| A2_10 | 16 | 25% | +8.66 | -7.12 | 12 | 9 · +209.8 | -0.29 · +2.96 | -0.90 | +0.775 | -43.1 | 1.15 · +0.847 · -44.0 | +9.25 | no | no |
| A1_5 | 25 | 36% | +13.85 | -0.48 | 15 | 10 · +447.9 | +1.04 · +4.41 | -0.10 | +0.862 | -49.7 | 1.24 · +0.884 · -46.4 | +9.25 | yes | no |
| A30_10 | 11 | 73% | +42.33 | +11.04 | 3 | 7 · +493.1 | +0.98 · +6.55 | +0.86 | +0.943 | -43.1 | 1.10 · +0.825 · -42.6 | +9.25 | yes | no |

### 2021-24 · ≥ $130M — N 45 trades · today: avg +6.69 · %/day +0.144 · max DD -26.7 · worst day -6.2 · giants (≥ +30) 6
RANDOM-ADD (1,000 draws, minute ∈ [30,120], no P&L condition): fires/draw median 41 · add-leg avg per fire median +5.82 · 90th pct +6.46 · Δ/trade 90th pct +5.88
| cell | fires | add WR | add avg | add w/o best 3 | own −10 stops | fires on giants · add Σ on them | Δ/trade (25 · 26 or era) | Δ w/o best 3 | combined %/day | combined max DD | bigger-base k · %/day · max DD | random-add 90th pct (per fire) | beats random | beats bigger base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_10 | 3 | 67% | +19.56 | +nan | 1 | 2 · +68.8 | +1.30 | -0.24 | +0.166 | -31.2 | 1.07 · +0.152 · -28.3 | +6.46 | n<8 | no |
| A2_10 | 5 | 40% | +0.95 | -10.10 | 3 | 2 · +23.1 | +0.11 | -0.72 | +0.142 | -26.7 | 1.11 · +0.157 · -29.3 | +6.46 | n<8 | no |
| A1_5 | 7 | 57% | +6.65 | -6.77 | 3 | 2 · +68.8 | +1.03 | -0.64 | +0.158 | -31.2 | 1.16 · +0.163 · -30.3 | +6.46 | n<8 | no |
| A30_10 | 1 | 0% | -10.09 | +nan | 1 | 0 · +0.0 | -0.22 | -0.24 | +0.138 | -31.2 | 1.02 · +0.147 · -27.2 | +6.46 | n<8 | no |

### 2025-26 · ENCORE_LOW $80–130M — N 32 trades · today: avg -0.41 · %/day -0.037 · max DD -63.1 · worst day -6.3 · giants (≥ +30) 2
RANDOM-ADD (1,000 draws, minute ∈ [30,120], no P&L condition): fires/draw median 30 · add-leg avg per fire median -1.28 · 90th pct -0.75 · Δ/trade 90th pct -0.69
| cell | fires | add WR | add avg | add w/o best 3 | own −10 stops | fires on giants · add Σ on them | Δ/trade (25 · 26 or era) | Δ w/o best 3 | combined %/day | combined max DD | bigger-base k · %/day · max DD | random-add 90th pct (per fire) | beats random | beats bigger base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_10 | 3 | 33% | +2.08 | +nan | 1 | 1 · +21.4 | +2.05 · -0.42 | -0.52 | -0.037 | -65.6 | 1.09 · -0.043 · -66.5 | -0.75 | n<8 | yes |
| A2_10 | 4 | 25% | -3.28 | -10.09 | 1 | 1 · +3.5 | -0.28 · -0.45 | -0.57 | -0.052 | -65.5 | 1.12 · -0.045 · -67.6 | -0.75 | n<8 | no |
| A1_5 | 8 | 38% | -0.07 | -9.06 | 4 | 1 · +21.4 | +2.05 · -0.71 | -1.56 | -0.049 | -71.6 | 1.25 · -0.053 · -71.5 | -0.75 | yes | no |
| A30_10 | 3 | 67% | +5.67 | +nan | 1 | 1 · +25.3 | +3.39 · -0.42 | -0.35 | -0.027 | -65.6 | 1.09 · -0.043 · -66.5 | -0.75 | n<8 | yes |

### 2021-24 · ENCORE_LOW $80–130M — N 0 trades · today: avg +nan · %/day +nan · max DD nan · worst day nan · giants (≥ +30) 0
RANDOM-ADD (1,000 draws, minute ∈ [30,120], no P&L condition): fires/draw median 0 · add-leg avg per fire median +0.00 · 90th pct +0.00 · Δ/trade 90th pct +nan
| cell | fires | add WR | add avg | add w/o best 3 | own −10 stops | fires on giants · add Σ on them | Δ/trade (25 · 26 or era) | Δ w/o best 3 | combined %/day | combined max DD | bigger-base k · %/day · max DD | random-add 90th pct (per fire) | beats random | beats bigger base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_10 | 0 | nan% | +nan | +nan | 0 | 0 · +0.0 | +nan | +nan | +nan | nan | 1.00 · +nan · nan | +0.00 | n<8 | no |
| A2_10 | 0 | nan% | +nan | +nan | 0 | 0 · +0.0 | +nan | +nan | +nan | nan | 1.00 · +nan · nan | +0.00 | n<8 | no |
| A1_5 | 0 | nan% | +nan | +nan | 0 | 0 · +0.0 | +nan | +nan | +nan | nan | 1.00 · +nan · nan | +0.00 | n<8 | no |
| A30_10 | 0 | nan% | +nan | +nan | 0 | 0 · +0.0 | +nan | +nan | +nan | nan | 1.00 · +nan · nan | +0.00 | n<8 | no |

2021-24 (≥ $130M) day-bootstrap studentised max-null p over the 4 cells: A1_10 0.202 · A2_10 0.735 · A1_5 0.533 · A30_10 0.996

## PASS check (frozen)
| cell | Δ 2025 | Δ 2026 | Δ 2021-24 | w/o best 3 25-26 · 21-24 | OOS p | fires 21-24 (≥ 8) | beats random (25-26 · 21-24) | beats bigger base (25-26 · 21-24) | max DD ≤ today × 1.5 (25-26 · 21-24) | LOW Δ 25-26 · 21-24 (fires) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_10 | +1.30 | +1.40 | +1.30 | -0.29 · -0.24 | 0.202 | 3 | y · n | n · n | y · y | +0.20 (3) · +nan (0) | NOT TESTABLE (2021-24 < 8 fires) |
| A2_10 | -0.29 | +2.96 | +0.11 | -0.90 · -0.72 | 0.735 | 5 | n · n | n · n | y · y | -0.41 (4) · +nan (0) | NOT TESTABLE (2021-24 < 8 fires) |
| A1_5 | +1.04 | +4.41 | +1.03 | -0.10 · -0.64 | 0.533 | 7 | y · n | n · n | y · y | -0.02 (8) · +nan (0) | NOT TESTABLE (2021-24 < 8 fires) |
| A30_10 | +0.98 | +6.55 | -0.22 | +0.86 · -0.24 | 0.996 | 1 | y · n | n · n | y · y | +0.53 (3) · +nan (0) | NOT TESTABLE (2021-24 < 8 fires) |

## Pre-registered fallback: pooled UNSEEN set = 2021-24 ≥ $130M ∪ LOW 2021-24 ∪ LOW 2025-26
N 77 trades · random-add per-fire avg median +2.80 · 90th pct +3.28
| cell | fires | add WR | add avg | add w/o best 3 | Δ/trade | Δ w/o best 3 | p (max-null, 4 cells) | beats random 90th | → |
|---|---|---|---|---|---|---|---|---|---|
| A1_10 | 6 | 50% | +10.82 | -8.40 | +0.84 | -0.34 | 0.295 | no | no |
| A2_10 | 9 | 33% | -0.93 | -7.82 | -0.11 | -0.63 | 0.853 | no | no |
| A1_5 | 15 | 47% | +3.06 | -3.68 | +0.60 | -0.60 | 0.466 | no | no |
| A30_10 | 4 | 50% | +1.73 | -10.13 | +0.09 | -0.27 | 0.688 | no | no |

## Add-leg anatomy (≥ $130M, both eras): how the fired adds ended
| cell | era | fires | own −10 stop | trail / fade / end | add avg on today's giants (N) | add avg on today's non-giants (N) | base avg on the fired trades |
|---|---|---|---|---|---|---|---|
| A1_10 | 2025-26 | 13 | 7 | 6 | +29.35 (8) | -9.81 (5) | +61.02 |
| A1_10 | 2021-24 | 3 | 1 | 2 | +34.39 (2) | -10.09 (1) | +32.99 |
| A2_10 | 2025-26 | 16 | 12 | 4 | +23.31 (9) | -10.19 (7) | +61.14 |
| A2_10 | 2021-24 | 5 | 3 | 2 | +11.56 (2) | -6.12 (3) | +26.56 |
| A1_5 | 2025-26 | 25 | 15 | 10 | +44.79 (10) | -6.77 (15) | +42.44 |
| A1_5 | 2021-24 | 7 | 3 | 4 | +34.39 (2) | -4.45 (5) | +14.72 |
| A30_10 | 2025-26 | 11 | 3 | 8 | +70.44 (7) | -6.87 (4) | +67.21 |
| A30_10 | 2021-24 | 1 | 1 | 0 | +nan (0) | -10.09 (1) | -2.68 |

## REAL ENCORE fills (information only; Binance 1m at the real entry price)
| pair | opened | booked | today walk | mark 30 / 60 / 120 min | A1_10 | A2_10 | A1_5 | A30_10 |
|---|---|---|---|---|---|---|---|---|
| RIVERUSDT | 2026-12-02T17:05 | +6.01 | +50.50 (signal) | -1.2 / -0.0 / +3.7 | — | — | — | — |
| EVAAUSDT | 2026-12-03T21:05 | -9.66 | -10.09 (stop) | -4.7 / -1.6 / -5.3 | — | — | — | — |
| RIVERUSDT | 2026-12-04T10:40 | -10.71 | -10.12 (stop) | +1.5 / +1.9 / +1.8 | — | — | — | — |
| STRKUSDT | 2026-12-08T03:05 | -10.15 | -10.09 (stop) | -7.2 / -1.4 / +0.8 | — | — | — | — |
| INITUSDT | 2026-12-17T15:15 | +2.41 | +2.51 (trail) | -0.8 / +4.4 / +3.4 | — | — | — | — |
Σ add legs: A1_10 +0.00 (0 fires) · A2_10 +0.00 (0 fires) · A1_5 +0.00 (0 fires) · A30_10 +0.00 (0 fires)

VERDICT per cell: A1_10 NOT TESTABLE (2021-24 < 8 fires) · A2_10 NOT TESTABLE (2021-24 < 8 fires) · A1_5 NOT TESTABLE (2021-24 < 8 fires) · A30_10 NOT TESTABLE (2021-24 < 8 fires)
Fallback (pooled unseen) observe candidates: none
