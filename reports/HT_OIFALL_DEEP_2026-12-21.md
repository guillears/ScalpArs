# HT_OIFALL_DEEP 2026-12-21 — "open interest falling + top traders cutting while up" (HT_GAP_PATH screen pick #1) → no observe line

Script scripts/HT_OIFALL_DEEP_2026-12-21.py (reads the HT_GAP_PATH decision points; no fetch) · raw reports/HT_OIFALL_DEEP_2026-12-21_raw.md.
Exploratory: 1 of 801 screened conditions, below its family-wise null (+0.28 vs +0.435 on 2025). Frozen as found, never re-fit.

## Rule
At a 5m close with the trade ≥ +1 % net: open interest down ≥ 0.10 % over 30 min AND the top-trader long/short position ratio not up over 30 min → sell (taker + 0.10 slip).
Theory (after the fact): squeeze fuel spent — shorts covering / top traders reducing longs while price is up.

## Effect — before → after (every fill of each set; one size 0.75 × 0.24375 × 8)
| set | N | %/fill before → after | Δ /fill | Δ w/o best 3 | day-boot 5th pct | fires | stops saved (Σ) | TPs cut (Σ) | %/day | max DD |
|---|---|---|---|---|---|---|---|---|---|---|
| Master (10-30 → 11-13) | 13 | +4.45 → +4.19 | **−0.25** | −0.33 | −0.70 | 1 (AKE) | 0 | 1 (−3.3) | +5.42 → +5.13 | 0.0 → 0.0 |
| Current batch (11-18 → 12-21, w/o EDEN + OUSDT 12-16) | 30 | +2.30 → +2.18 | **−0.12** | −0.14 | −0.38 | 1 (RIVER) | 0 | 1 (−3.6) | +2.81 → +2.66 | −11.6 → −11.6 |
| Current batch incl. EDEN + OUSDT 12-16 | 32 | +1.90 → +1.94 | +0.05 | – | – | 2 | 1 (OUSDT +5.2) | 1 | +2.37 → +2.43 | −16.9 → −16.9 |
| Backtest 2025 | 120 | +0.15 → +0.36 | +0.20 | +0.02 | −0.06 | 17 | 9 (+53.7) | 7 (−29.3) | −0.02 → +0.10 | −50.8 → −31.8 |
| Backtest 2026 | 216 | −0.22 → +0.13 | +0.35 | +0.25 | +0.12 | 43 | 25 (+144.2) | 18 (−69.4) | −0.38 → −0.02 | −84.8 → −63.0 |
| Backtest all | 336 | −0.09 → +0.21 | +0.30 | +0.23 | +0.13 | 60 | 34 (+198.0) | 25 (−98.7) | −0.20 → +0.04 | −84.8 → −63.0 |

Backtest by half-year: 2025-H1 +0.52 · **2025-H2 0.00** · 2026-H1 +0.65 · **2026-H2 +0.16 (w/o best 3 +0.01, boot 5th −0.12)** — the gain sits in the two
bad half-years (HT −0.76 / −0.90 %/fill); in the half-years HT made money it adds ~nothing.

## Stress tests
- **Timing placebo:** on the same 63 fired trades, selling at a RANDOM moment while ≥ +1 % up gives Δ +1.82 (5–95 % +1.68 … +2.00) vs the signal's +1.55
  — the signal's moment is no better than random (100 % of draws beat it). Its information is WHICH trades (35 of 63 fired trades were today's stops), not WHEN.
- **Dose-response:** OI alone (any top-trader move) does as well or better in the backtest (2026 +0.61 … +0.63) and the top-trader leg alone loses
  (2025 −0.46) → the "top traders cutting" half adds nothing; stricter OI cuts (−0.5 … −2 %) don't improve it. No dose-response.
- **Real fills:** 3 fires in all — AKE 11-05 (+6 → +2.72), RIVER 12-12 (+6 → +2.37), OUSDT 12-16 (−4.10 → +1.05, a motivating case). EDEN never fired.
- **Plain take-profit check:** "sell at the first 5m close ≥ +1 %" is also +0.19 in BT 2026 but −1.66 / −0.83 on real master / batch — the 2026
  backtest rewards almost any early exit; real HT fills do not.

## Verdict
No observe line, NO CHANGE. Reasons: a screen pick below its null · no timing information (placebo) · no dose-response, half the rule inert · the
backtest gain is concentrated in HT's losing half-years and fades to ≈ 0 in the latest (2026-H2) · real fills 0 for 2 (+1 motivating). Real master and
current batch, which lead per MASTER OVER BACKTEST, are negative.
