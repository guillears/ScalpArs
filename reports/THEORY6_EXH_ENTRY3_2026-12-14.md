# THEORY6 ⑫ ⑬ ⑭ — EXH entry: late signal · move already taken · stop inside the noise (2026-12-14)

Run EXACTLY as pre-registered in `reports/THEORY6_ADDENDUM4_EXH_LATE_TAKEN_WILD_2026-12-14_PREREG.md` (common rules: THEORY6 §1). Research only, nothing in the bot changes.
Script `scripts/THEORY6_EXH_ENTRY3_2026-12-14.py` · per-fill data `reports/THEORY6_EXH_ENTRY3_2026-12-14_data/` (batch_exh_fills.csv, bt_exh_zones.csv.gz, verdict.json).

**Question.** Operator (MIRAUSDT 12-14): are EXH entries bad when ⑫ the signal is late (the RSI cross came from a crash bar, or price is already far under the 24 h high), ⑬ another sleeve has just taken the move on the same coin (DIST/EXH TP ≤ 60 min before), or ⑭ the 6 % stop cap sits inside the coin's noise (stop ÷ 15m ATR < 0.75)?

**Method.** The zones, cuts, Bonferroni (two-sided 98.33 % day-block CI, 4,000 resamples, seed 14) and pass legs come from the pre-registration, unchanged. Batch = real fills, booked %, IN-SAMPLE. Backtest = 1,672 kept EXH fills on today's exit (w7), and it decides. Before → after = the zone blocked; one-size DCR at X = 0.609 over every calendar day (exit day); max DD and worst day come from the same path.

**Deviations / definitions (stated, not changing any cut).** (a) Signal bar = the 15m bar closing at the entry. Backtest: the local futures 1m bars in [te − 15 m, te). Real: opened_at floored to 15 min, read from fapi 5m. 24 h high = max high in [signal − 24 h, signal). (b) Real ⑬ uses every real DIST/EXH FRENZY_TP close in the export, as traded (37). (c) Real episodes = pair × UTC day (proxy); backtest episodes = the B28 `ep`. (d) "Same sign DESIGN / HOLDOUT" was read as the zone avg < 0 in both; "worse" as zone avg < rest avg. (e) "No day/pair ≥ 50 % of the loss" uses the share of the zone's gross loss (Σ losing fills). (f) The MIRA 12-14 16:15 EXH is not in the newest export (opened after 16:09), so it is excluded. As in-sample context only: its signal bar was −24.0 %, the signal close sat −34.8 % under the 24 h high, and a DIST TP landed at ≈ 16:01, so it falls in ⑫ and ⑬. Outcome unknown. (g) Structural note on ⑬: in the backtest an EXH signal never follows an EXH TP within 60 min on the same pair (minimum gap 67 min), so ⑬ = after a DIST TP only.

## ① CURRENT BATCH — real EXH fills on today's stack (IN-SAMPLE)

Export scalpars_orders_paper_2026-12-14_16-09-59.csv: 67 closed EXH fills 11-18 → 12-14 (0 open in the export; the MIRA 12-14 16:15 EXH opened after this export and is NOT in it — excluded). Today's stack: 54 kept (13 blocked today, B30 today_stack). Real DIST/EXH TP closes used for ⑬: 37. 24 h high scored on 54 / 54, signal bar on 54 / 54. Booked %, exit-day DCR 11-18 → 12-14 at X = 0.609375. Episodes = pair × UTC day (proxy).

Batch kept: 54 · 54% · +0.78 · breakeven WR 47%

| zone | zone N · WR · avg | rest N · WR · avg | days | episodes | zone avg 98.33 % CI | zone − rest 98.33 % CI | total % before → after | DCR %/day before → after | max DD % | worst day % |
|---|---|---|---|---|---|---|---|---|---|---|
| ⑫ LATE (bar ≤ −15 % OR ≤ −25 % under 24 h high) | 1 · 100% · +6.96 | 53 · 53% · +0.67 | 1 | 1 | [+nan, +nan] | [+4.65, +7.93] | +42.3 → +35.3 | +0.839 → +0.682 | -15.6 → -15.6 | -10.2 → -10.2 |
| ⑫s bar ≤ −10 % OR ≤ −20 % (sens.) | 2 · 100% · +6.90 | 52 · 52% · +0.55 | 2 | 2 | [+6.83, +6.96] | [+4.65, +7.92] | +42.3 → +28.5 | +0.839 → +0.539 | -15.6 → -15.6 | -10.2 → -10.2 |
| ⑬ TAKEN (DIST/EXH TP ≤ 60 min before) | 1 · 0% · -5.71 | 53 · 55% · +0.90 | 1 | 1 | [+nan, +nan] | [-8.48, -4.97] | +42.3 → +48.0 | +0.839 → +0.966 | -15.6 → -15.6 | -10.2 → -10.2 |
| ⑬s 120 min (sens.) | 1 · 0% · -5.71 | 53 · 55% · +0.90 | 1 | 1 | [+nan, +nan] | [-8.48, -4.97] | +42.3 → +48.0 | +0.839 → +0.966 | -15.6 → -15.6 | -10.2 → -10.2 |
| ⑭ NOISE (stop ÷ ATR < 0.75) | 0 | 54 · 54% · +0.78 | 0 | 0 | [+nan, +nan] | [+nan, +nan] | +42.3 → +42.3 | +0.839 → +0.839 | -15.6 → -15.6 | -10.2 → -10.2 |
| ⑭s < 1.0 (sens.) | 4 · 25% · -2.69 | 50 · 56% · +1.06 | 4 | 4 | [-6.11, +3.80] | [-8.65, +6.49] | +42.3 → +53.0 | +0.839 → +1.092 | -15.6 → -12.2 | -10.2 → -10.2 |
| UNION ⑫ ∪ ⑬ ∪ ⑭ | 2 · 50% · +0.63 | 52 · 54% · +0.79 | 2 | 2 | [-5.71, +6.96] | [-8.08, +7.58] | +42.3 → +41.0 | +0.839 → +0.809 | -15.6 → -15.6 | -10.2 → -10.2 |

MIRA 12-14 (IN-SAMPLE, shown, never deciding): 15:15 bar -1.2% · -12.1% vs 24 h high · TP≤60 False · stop/ATR 1.50 → -5.91
Batch zone fills by the prereg cut: ⑫ 1 · ⑬ 1 · ⑭ 0; bar_ret min -18.4% · off_hi min -22.3% · stop/ATR min 0.90

## ③ BACKTEST — the 1,672 kept EXH fills, today's exit (w7) — DECIDES

Kept 1672 · 52% · +1.16 · 585 days · 1166 episodes · breakeven WR 41.9% · calendar 2024-06-02 → 2026-11-16. Coverage: signal bar scored 1672 / 1672, 24 h high 1672 / 1672, stop/ATR 1672 / 1672; ⑬ TP sources: DIST 526 TPs of 1493 kept + EXH 837 TPs. Unscored fills count as REST (n/a when 0).

| zone | zone N · WR · avg | rest N · WR · avg | days | episodes | zone avg 98.33 % CI | zone − rest 98.33 % CI | total % before → after | DCR %/day before → after | max DD % | worst day % |
|---|---|---|---|---|---|---|---|---|---|---|
| ⑫ LATE | 29 · 52% · +0.73 | 1643 · 52% · +1.17 | 23 | 29 | [-2.19, +3.32] | [-3.28, +2.40] | +1945.7 → +1924.4 | +1.180 → +1.168 | -42.3 → -42.3 | -23.3 → -23.3 |
| ⑬ TAKEN 60 min | 13 · 69% · +3.03 | 1659 · 52% · +1.15 | 13 | 13 | [-0.87, +6.06] | [-2.48, +5.78] | +1945.7 → +1906.2 | +1.180 → +1.153 | -42.3 → -42.3 | -23.3 → -23.3 |
| ⑭ NOISE < 0.75 | 28 · 54% · +0.84 | 1644 · 52% · +1.17 | 22 | 24 | [-1.92, +3.50] | [-3.22, +2.26] | +1945.7 → +1922.1 | +1.180 → +1.165 | -42.3 → -42.5 | -23.3 → -23.3 |
| UNION ⑫ ∪ ⑬ ∪ ⑭ (counted once) | 49 · 55% · +1.16 | 1623 · 52% · +1.16 | 37 | 44 | [-0.87, +3.06] | [-2.07, +1.99] | +1945.7 → +1888.9 | +1.180 → +1.144 | -42.3 → -42.5 | -23.3 → -23.3 |

Overlap: fills in ≥ 2 zones 19 · ⑫∩⑬ 3 · ⑫∩⑭ 17 · ⑬∩⑭ 3

### Sensitivities (reported, not decisive)

| zone | zone N · WR · avg | rest N · WR · avg | days | episodes | zone avg 98.33 % CI | zone − rest 98.33 % CI | total % before → after | DCR %/day before → after | max DD % | worst day % |
|---|---|---|---|---|---|---|---|---|---|---|
| ⑫s bar ≤ −10 % OR ≤ −20 % | 75 · 53% · +0.95 | 1597 · 52% · +1.17 | 58 | 71 | [-0.67, +2.60] | [-1.87, +1.51] | +1945.7 → +1874.3 | +1.180 → +1.139 | -42.3 → -42.5 | -23.3 → -23.3 |
| ⑫ leg bar ≤ −15 % only | 18 · 56% · +1.10 | 1654 · 52% · +1.16 | 17 | 18 | [-2.74, +5.39] | [-3.86, +4.04] | +1945.7 → +1925.9 | +1.180 → +1.168 | -42.3 → -42.3 | -23.3 → -23.3 |
| ⑫ leg ≤ −25 % under high only | 22 · 45% · -0.05 | 1650 · 52% · +1.18 | 16 | 22 | [-3.43, +3.00] | [-4.68, +2.02] | +1945.7 → +1946.7 | +1.180 → +1.181 | -42.3 → -42.3 | -23.3 → -23.3 |
| ⑬s 120 min | 23 · 70% · +3.02 | 1649 · 52% · +1.14 | 22 | 22 | [-0.14, +5.79] | [-1.41, +4.65] | +1945.7 → +1876.3 | +1.180 → +1.137 | -42.3 → -42.3 | -23.3 → -23.3 |
| ⑬ via DIST TP only (60) | 13 · 69% · +3.03 | 1659 · 52% · +1.15 | 13 | 13 | [-0.87, +6.06] | [-2.48, +5.78] | +1945.7 → +1906.2 | +1.180 → +1.153 | -42.3 → -42.3 | -23.3 → -23.3 |
| ⑬ via EXH TP only (60) | 0 | 1672 · 52% · +1.16 | 0 | 0 | [+nan, +nan] | [+nan, +nan] | +1945.7 → +1945.7 | +1.180 → +1.180 | -42.3 → -42.3 | -23.3 → -23.3 |
| ⑭s < 1.0 | 109 · 65% · +2.36 | 1563 · 51% · +1.08 | 63 | 84 | [+1.06, +3.65] | [-0.11, +2.66] | +1945.7 → +1688.5 | +1.180 → +1.018 | -42.3 → -43.4 | -23.3 → -23.3 |

### DESIGN / HOLDOUT and half-years (zone vs rest, N · WR · avg)

| zone | DESIGN | HOLDOUT | 2024-H1 | 2024-H2 | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|---|---|---|
| ⑫ LATE | 3 · 67% · +2.56 vs +1.01 | 26 · 50% · +0.52 vs +1.23 | 0 vs +1.91 | 1 · 0% · -6.19 vs +1.38 | 2 · 100% · +6.93 vs +0.54 | 15 · 47% · +0.07 vs +1.04 | 4 · 50% · +0.85 vs +1.30 | 7 · 57% · +1.31 vs +1.40 |
| ⑬ TAKEN 60 min | 3 · 67% · +3.16 vs +1.00 | 10 · 70% · +3.00 vs +1.20 | 0 vs +1.91 | 1 · 100% · +6.93 vs +1.32 | 2 · 50% · +1.27 vs +0.60 | 6 · 67% · +2.56 vs +0.99 | 1 · 100% · +6.93 vs +1.28 | 3 · 67% · +2.56 vs +1.39 |
| ⑭ NOISE < 0.75 | 5 · 60% · +1.68 vs +1.01 | 23 · 52% · +0.66 vs +1.23 | 0 vs +1.91 | 2 · 50% · +0.37 vs +1.35 | 3 · 67% · +2.56 vs +0.57 | 13 · 54% · +0.88 vs +1.01 | 2 · 50% · +0.37 vs +1.30 | 8 · 50% · +0.37 vs +1.41 |

### Expectancy-bar legs on the BLOCKED cohort (1×, backtest)

| zone | ① WR < BE | ② avg < 0 @98.33 % | ③ ≥ 8 days · no day/pair ≥ 50 % | ④ N ≥ 15 | DESIGN & HOLDOUT avg < 0 | worse ≥ 2/3 half-years (≥ 10 zone) | PASS |
|---|---|---|---|---|---|---|---|
| ⑫ LATE | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | ✗ |
| ⑬ TAKEN 60 min | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ |
| ⑭ NOISE < 0.75 | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | ✗ |
- ⑫ LATE: zone WR 52% vs BE 42% · zone avg CI [-2.19, +3.32] · days 23 · top day 15% / pair 7% of the zone gross loss · DESIGN / HOLDOUT avg +2.56 / +0.52 · half-years ≥ 10 zone fills worse: 2025-H2 ✓
- ⑬ TAKEN 60 min: zone WR 69% vs BE 42% · zone avg CI [-0.87, +6.06] · days 13 · top day 27% / pair 27% of the zone gross loss · DESIGN / HOLDOUT avg +3.16 / +3.00 · half-years ≥ 10 zone fills worse: none
- ⑭ NOISE < 0.75: zone WR 54% vs BE 42% · zone avg CI [-1.92, +3.50] · days 22 · top day 8% / pair 8% of the zone gross loss · DESIGN / HOLDOUT avg +1.68 / +0.66 · half-years ≥ 10 zone fills worse: 2025-H2 ✓
## Verdicts (backtest decides; batch in-sample)

| hypothesis | batch (in-sample) | backtest zone vs rest | legs passed | verdict |
|---|---|---|---|---|
| ⑫ LATE SIGNAL | 1 fill, +6.96 (REUSDT, bar −18 %) | 29 · 52 % · +0.73 vs +1.17; CI [−2.19, +3.32]; DESIGN +2.56 / HOLDOUT +0.52 | 3 / 6 (WR above BE, avg not < 0) | **REFUTED as a filter.** The zone is profitable in both eras. Slightly worse than the rest, but the gap is far inside its CI, so not even size information. The "≤ −25 % under the high" leg alone (22 · −0.05) is a sensitivity row and does not decide. |
| ⑬ MOVE ALREADY TAKEN | 1 fill, −5.71 (ROBO, after a DIST TP) | 13 · 69 % · +3.03 vs +1.15 | 2 / 6 (N 13 < 15) | **REFUTED: it runs opposite to the theory.** Shorting right after a DIST TP did better. At 120 min: 23 · 70 % · +3.02. |
| ⑭ STOP INSIDE THE NOISE | 0 fills (min stop/ATR 0.90) | 28 · 54 % · +0.84 vs +1.17; CI [−1.92, +3.50] | 3 / 6 | **REFUTED.** Sensitivity < 1.0 points the other way: 109 · 65 % · +2.36, CI [+1.06, +3.65], zone − rest CI [−0.11, +2.66]. High-ATR capped-stop coins did better. |
| UNION | 2 · +0.63 vs +0.79 | 49 · 55 % · +1.16 vs +1.16 | — | **No information.** Blocking all three: total +1,946 → +1,889 %, DCR +1.180 → +1.144 %/day, max DD −42.3 → −42.5 %. |

**What it means.** None of the three operator theories splits the EXH backtest. The late, after-DIST and wild-coin entries all stay profitable and well above EXH's 42 % breakeven WR, and blocking any of them lowers DCR. The MIRA sequence (EXH stopped, DIST +10 %, a late EXH) is one in-sample window. In 2.5 years, the backtest's 13 "after a DIST TP" EXH signals won 69 % of the time. The lever on EXH stays sizing and entry selection by other means, not these three cuts. No observe line is proposed: none of the three passed any decisive leg in the theory's direction.


Review notes (deep review 12-14, no number or verdict changes): ⑬ is coded with ≤ (a TP exactly at the signal time would count; the PREREG says strictly
before) — no backtest zone fill has a 0 gap (min 3 min). The "worse in ≥ 2 / 3 half-years" leg passes when only ONE half-year holds ≥ 10 zone fills
(⌈2/3 · 1⌉ = 1) — that is why ⑫ / ⑭ show ✓ there; verdicts unchanged (both fail other legs). The MIRA 16:15 figures in (f) come from the chat read of
the live klines, not from this script. No EXH signal within 60 min of an EXH TP on the same pair: after a −7 % TP the 15m RSI must climb back above 70
and cross down again (min gap 67 min) — not the one-position rule.
