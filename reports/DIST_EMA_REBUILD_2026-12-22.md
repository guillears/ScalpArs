# DIST_EMA_REBUILD 2026-12-22 — price vs EMA13 / EMA5 at entry, rebuilt on the DIST backtest → backtest contradicts the real batch; NO CHANGE

Script scripts/DIST_EMA_REBUILD_2026-12-22.py · raw reports/DIST_EMA_REBUILD_2026-12-22_raw.md.

**Question (operator 12-21/22):** KAT1 (shorted 6 % above EMA13, RSI 79, ADX rising → +5.4 % against, then TP) vs KAT2 (shorted at EMA13 after the
turn → clean TP). In the 29 real DIST fills (Exit B) "above EMA13" looked BETTER (18 · 50 % · +2.07 vs 11 · 27 % · −1.03). EMA13 / EMA5 are not in
the backtest file → rebuilt (blind spot).

**Method:** the live stamp formula (services.indicators.calculate_indicators on 99 closed 5m bars + the fill bar at the fill price). Parity on the 33 real
DIST fills: median |Δ| EMA13 distance 0.03 pts, EMA5 0.06, same sign 100 % / 100 %, ADX Δ sign 94 %. Backtest = the DIST_WL_2026-12-19 today's-stack set
(1,493 → 1,472 rebuilt), Exit B (net_LIVE).

| split (direction frozen from the real batch: yes = better) | yes | no | 2026 yes vs no |
|---|---|---|---|
| price above EMA13 | 1,069 · 41 % · +0.72 | 403 · 48 % · **+1.53** | +0.46 vs **+2.55** |
| price above EMA5 | 456 · 39 % · +0.51 | 1,016 · 44 % · +1.13 | −0.44 vs +1.77 |
| above EMA5 ∧ ADX rising (KAT1 profile) | 326 · 39 % · +0.51 | 1,146 · 44 % · +1.06 | −0.89 vs +1.59 |
| RSI 5m ≥ 70 | 382 · 39 % · +0.66 | 1,090 · 44 % · +1.04 | −0.56 vs +1.74 |

EMA13 distance quintiles: Q1 (≤ −0.7 %, already turned) 52 % · **+2.02** · Q2 +0.94 · Q3 +0.67 · Q4 +0.80 · Q5 (≥ +3.7 %, most stretched) 39 % · +0.27 —
Q1 best, Q5 worst, the middle flat (not a clean slope; 2023 / 2024 lean the other way, 2025 / 2026 this way). Parity: EMA13 / EMA5 sign 100 %, ADX Δ 94 %.

**Meaning:** the backtest says the KAT2 profile is the better short and the more a DIST short is taken above EMA13 the worse it does — the opposite of
the 29-trade real batch (that split is noise at N 29). Pooled, no band loses (Q5 +0.27); **but in 2026 the stretched cohorts lose**: above EMA5 ∧ ADX
rising (KAT1 profile) 94 fills · 30 % · −0.89 %/fill on 86 days (below DIST breakeven ≈ 36 %), above EMA5 147 · −0.44, RSI ≥ 70 134 · −0.56, Q5 124 · −0.25.
That direction was NOT pre-registered (the frozen one was refuted) and the locked expectancy bar was not run → **NO CHANGE**; it is a candidate for a
frozen observe line or a pre-registered window-bootstrap run. A size tilt toward turned coins fails the multiplier bar (WR 52 % < 70 %).
