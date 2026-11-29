# WILLY_HT — safety margin on FAILED_SPIKE (0.02 / 0.03 / 0.04 %) and a tighter price cap (2026-11-29, research only)
**Verdict: 🔴 add neither (not proven; operator 11-29: keep both as they are).** Cells: N · win rate · avg net % (DCR = %/day). Outcome = today's exit (+6 net / −4 / 24 h) re-walked on 1m from each fill's OWN entry price (drift included). Today's filters = FAILED_SPIKE + NEAR_HIGH + BURST → **25 of 65 HT fills: 25 · 76 % · +3.63** (B25 8 · B26 4 · B27 0 · B28 13, incl. 3 from 11-29). DCR at one size 0.61 ×, every calendar day (11-29 is a partial day).
**Prior studies:** FAILED_SPIKE cut moved DOWN only (−1, −3: DL 664); 1 % cap by direction (DL 660). A small positive margin and a tighter cap are new.
**Cohort vs earlier counts:** HT_FILTER_RERUN 21 + 3 fills of 11-29 = 24; NEAR_HIGH judged at the engine's DECISION price (not the fill price) also keeps KGEN 11-11 → 25 (= FAILED_SPIKE_AUDIT's 22 + 3; KGEN as its 22nd is inferred).

## FAILED_SPIKE margin (refuse ≤ cut)
| Cut | Killed, real | Master 12 · +5.29 · DCR +1.40 → | B28 13 · +2.11 · DCR +1.32 → | All real 25 · +3.63 · DCR +1.41 → | Rebuild 260 · −0.02 · DCR −0.02 · DD −44 (killed → kept) |
|---|---|---|---|---|---|
| ≤ 0.02 | **0** (TAG is 0.021) | – | – | – | 4 · +1.06 → −0.03 · DCR −0.03 · DD −46 |
| ≤ 0.021 (TAG only) | 1 · −4.10 | – | 12 · +2.62 · +1.52 | 24 · +3.96 · +1.47 | same |
| **≤ 0.03** (= 0.04 = 0.05 = 0.1 on real) | 2 · 50 % · **+0.99** (INIT B26 +6.08, TAG −4.10) | 11 · +5.22 · +1.27 | 12 · +2.62 · +1.52 | 23 · +3.86 · +1.38, Σ 90.8 → 88.9 | 6 · +1.03 → −0.04 (0.04: 8 · +1.01 → −0.05) · DCR −0.03 · DD −46 / −47 |
| ≤ 0.2 | 3 · 67 % · +2.66 | 10 · +5.14 · +1.14 | 12 · +2.62 · +1.52 | 22 · +3.77 · +1.29 | 32 · +0.44 → −0.08 · DCR −0.03 · DD −45 |
| ≤ 0.3 | 4 · 75 % · +3.49 | 9 · +5.04 · +1.00 | 12 · +2.62 · +1.52 | 21 · +3.66 · +1.19 | 50 · +0.45 → −0.13 · DCR −0.04 · DD −48 |
| ≤ 0.5 | 6 · 67 % · +2.64 | 8 · +4.92 · +0.87 | 11 · +3.24 · +1.71 | 19 · +3.95 · +1.16 | 75 · +0.02 → −0.03 · DCR −0.02 · DD −38 |
| ≤ 1.0 | 12 · 75 % · +3.48 | 6 · +4.55 · +0.61 | 7 · +3.10 · +1.02 | 13 · +3.77 · +0.76 | **112 · −0.25 → 148 · +0.16 · DCR +0.01 · DD −21** (the one cut the rebuild likes; real fills say the opposite) |
Master per batch at ≤ 0.03: B25 8 unchanged · B26 4 · +6.02 · DCR +3.61 → 3 · +6.00 · +2.70 · B27 none. LOO all real +3.48 … +3.96 → +3.70 … +4.23. B28 gains at every cut except ≤ 1.0 while master loses at each.

## Price cap (refuse when worse by more than; both engine stages — scan and order)
| Cap | Killed, real | Master → | B28 → | All real → |
|---|---|---|---|---|
| 0.98 | **0** (TAG is 0.9792) | – | – | – |
| 0.95 / 0.9 / 0.8 | 1 (TAG) | – | 12 · +2.62 · +1.52 | 24 · +3.96 · +1.47 (LOO +3.80 … +4.31) |
| 0.7 | 3 · 67 % · +2.62 | 11 · +5.22 · +1.27 | 11 · +2.32 · +1.24 | 22 · +3.77 · +1.29 (LOO +3.60 … +4.15) |
| 0.6 = 0.5 | 5 · 60 % · +1.95 | 10 · +5.14 · +1.13 · DD 0 → −2.5 | 10 · +2.96 · +1.44 | 20 · +4.05 · +1.26 (LOO +3.88 … +4.49) |
| 0.4 | 8 · 75 % · +3.65 | 9 · +4.89 · +0.96 | 8 · +2.20 · +0.85 | 17 · +3.63 · +0.96 (LOO +3.47 … +4.11) |
| 0.3 | 10 · 80 % · +4.12 | 7 · +4.57 · +0.70 | 8 · +2.20 · +0.85 | 15 · +3.31 · +0.77 |
B25 8 · +4.92 · +1.17 → 0.7: 7 · +4.77 · +1.00 · 0.5: 6 · +4.56 · +0.81 · 0.4: 5 · +3.99 · +0.59. Caps 0.95–0.8 DO improve B28 with no winner lost — on one trade, the one that raised the question: not proven, not "no benefit".
Drift vs result: rank correlation 0.00 (65 fills), −0.13 (25); luck p for drift > 0.5 among the 25: 0.15. Every one of the 25 has the same outcome type if entered at its decision price (checked by the deep review).
HT setups the cap refused (DL 660 study, prices rebuilt from ticks, 1.00–1.48 % worse): 5 · 60 % · +2.00, NOT screened by today's filters (of the four with a known vs_vwap, two pass FAILED_SPIKE, both hit +6).

## TAG
Tick 0.0000001 = 0.015 % of its price, so 0.021 % ≈ 1.4 ticks. Decision price 0.0006638 (0.10 % BELOW the spike average: FAILED_SPIKE judges the 5m close, 0.021 % above); fill 0.00067096, 0.98 % above the average, 1.08 % above the decision price (order drift 0.979 + book walk 0.098; the cap covers the drift only). Entered at the decision price it still stops (stop ≈ 0.000638; 0.0006217 at 11:11) and never reaches +6 (0.0007041; max before the stop 0.0006959).
**New, untested idea:** judge FAILED_SPIKE at the decision price. TAG is the only one of the 25 it would have refused (N 1). 👁 Watch only: next review, also price what it would ADMIT (closes ≤ average with the decision above).

## Caveats
25 trades; the +6 exit and the filters were chosen on the same fills; the margin / cap options in question kill 0–5 trades (gate N ≥ 15); the rebuild has no drift; BURST rebuilt; exports are local (git-ignored). Script: scripts/HT_MARGIN_STUDY_2026-11-29.py (tables .txt beside). Post-review corrections: cohort 24 → 25, cap read at both stages (0.4 / 0.3 rows), TAG's decision price and distance, the ≤ 1.0 row added.
