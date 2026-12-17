# HT — buyer pause near the TP in crowded coins (2026-12-16)

Pre-registered: reports/HT_CROWDED_PAUSE_2026-12-16_PREREG.md. Research only.

Parity: 363 of 363 fills walked; today's exit within 0.01 of the DL 755 net on 99.7 % (outliers: ONEUSDT — funding data, as DL 768).
Today's exit: 363 · WR 41 % · avg +0.08 · TP 148 · STOP 214

## ① The pause, split by crowding (fills where it fires)

| rule | fires | saved (today STOP) | cut (today TP) | TIME | Δ on fires | mean Δ all fills | DESIGN Δ (fires) | HOLDOUT Δ (fires) |
|---|---|---|---|---|---|---|---|---|
| **crowded pause (primary)** | 10 | 4 | 6 | 0 | -0.46 | -0.013 | +0.043 (1) | -0.040 (9) |
| pause in calm coins | 105 | 38 | 66 | 1 | -0.25 | -0.072 | -0.213 (39) | -0.003 (66) |
| pause, no crowding condition (taker-fade family) | 113 | 41 | 71 | 1 | -0.27 | -0.084 | -0.171 (40) | -0.042 (73) |

## ② Primary — crowded pause

- mean Δ -0.013 %/fill · day-block 95 % CI -0.085 … +0.067 · without the best day -0.032
- per half-year (Δ · fires): 2025-H1 +0.111 · 1 · 2025-H2 +0.000 · 0 · 2026-H1 -0.053 · 5 · 2026-H2 -0.033 · 4
- luck test (crowded flag permuted across the 113 fills where the pause fires, 8 crowded): Δ -0.012 vs 95th pct +0.052 (p 0.56)
- one size X 1.4625: %/day -0.087 → -0.095 · max DD -87.8 → -89.2 · worst day -18.0 → -18.0
- legs: CI > 0 ✗ · both eras with ≥ 5 fires ✗ · luck ✗ · without best day ✗ · DCR up, DD not worse ✗ → **FAIL**

How often HT trades are in a crowded coin when the pause fires: 8 of 113 pauses; crowded pauses: saved 3 · cut 5; calm pauses: saved 38 · cut 66.

## ③ Real HT fills (in-sample; OUSDT motivated the rule) — 38

- crowded pause: today +3.11/fill → +3.10 · fires 2 (saved 1 · cut 1)
- pause without crowding: → +2.40 · fires 16 (saved 3 · cut 13)
- OUSDT 12-16: today -4.15 → crowded pause +2.18 (fires at 13:33 UTC)
