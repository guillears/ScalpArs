# HT_PREMIUM backtest step 2026-12-21 — raw (frozen rule + bar: reports/HT_PREMIUM_2026-12-21_PREREG.md, report HT_PREMIUM_2026-12-21.md)

**N reconcile:** BT fills 336 → priced 336 (2025 120 · 2026 216); no premium / price data 0: []
**Parity (net-exact today walk vs the HT_DELAY D0 walk):** same sign 100% · mean gap +0.06

| set | N | today %/fill | rule %/fill | Δ /fill | fires | stops saved (Σ Δ) | TPs cut (Σ Δ) | other fires (Σ Δ) | DCR today → rule | max DD | worst day |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BT 2025 | 120 | +0.15 | +0.27 | +0.113 | 13 | 6 (+35.5) | 7 (-21.9) | 0 (+0.0) | -0.024 → +0.048 | -50.8 → -39.0 | -12.0 → -12.0 |
| BT 2026 | 216 | -0.22 | -0.21 | +0.009 | 22 | 9 (+52.5) | 13 (-50.6) | 0 (+0.0) | -0.376 → -0.350 | -84.8 → -81.9 | -18.0 → -18.0 |
| BT all | 336 | -0.09 | -0.04 | +0.046 | 35 | 15 (+87.9) | 20 (-72.5) | 0 (+0.0) | -0.197 → -0.148 | -84.8 → -81.9 | -18.0 → -18.0 |

**Frozen bar:**

- Δ BT 2025 > 0: +0.113 → pass
- Δ BT 2026 > 0: +0.009 → pass
- pooled w/o best 3 > 0: -0.014 → FAIL
- day-block 95 % lower > 0: -0.083 → FAIL

**Verdict: NO CHANGE** (2 / 4)

Fires: 35 on 34 days · median fire minute 19 · fired trades: today +1.67 → rule +2.11 %/fill; today's outcome of fired trades {'TP': 20, 'STOP': 15}

