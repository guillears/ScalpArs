# HT_PREMIUM 2026-12-21 — futures vs spot (premium index) on WILLY_HT fills → primary NO CHANGE; one post-hoc lead for a backtest

Pre-registration: reports/HT_PREMIUM_2026-12-21_PREREG.md · script scripts/HT_PREMIUM_2026-12-21.py · raw reports/HT_PREMIUM_2026-12-21_raw.md.

## Question
EDENUSDT HT 12-21: futures sat 0.85 % below spot at the entry and 1.23 % below at 07:40, next to the price top, while open interest rose.
Operator: "This is interesting for EDEN! analise deeply, and for all HT trades, specially loosers vs winners".

## Method
45 real HT fills on today's stack (master 13 + batch 32, EDEN incl.; today's walk = booked on 45 / 45 signs, gap −0.07). Binance premium index 5m
closes from 2 h before entry to 25 h after (45 / 45 fetched). Part A = premium before entry, winners vs losers. Part B = sell at the first 5m premium
close ≤ −1.00 % (primary), 9 sensitivity cells.

## Part A — the premium at entry does not separate winners from losers
| read (both blocks) | result |
|---|---|
| median premium before entry | winners −0.01 % · losers 0.00 % |
| rank AUC (1 h mean / last 5m / 1 h change) | 0.56 / 0.49 / 0.51 (0.50 = coin flip) |
| premium ≤ −1.0 % at entry | **8 fills · 75 % · +3.48 %/fill** (BLUR −7.1, CYBER −8.1, OUSDT 12-18 −7.2, VANA −5.4, NOT −4.6 … all TP) |
| premium −1.0 … −0.5 % | 2 · 0 % · −4.10 (EDEN, and one other) |
| premium > −0.2 % | 31 · 71 % · +3.03 |

A deep futures discount in an HT coin is normal (futures sell off harder than spot during the spike) and those trades mostly WIN — crowded shorts are
squeeze fuel (as DL 662). EDEN's −0.9 … −1.2 % was mild by comparison. After the entry (descriptive only): the lowest premium inside the trade is
winners −0.16 % vs losers −0.24 % — almost the same.

## Part B — selling when futures are ≥ 1 % under spot: NO CHANGE
| cell | master Δ (w/o best 1) | batch Δ (w/o best 1) | fires m / b | stops saved / TPs cut | DCR %/day 3.04 → | max DD −16.9 → |
|---|---|---|---|---|---|---|
| **−1.00 % (primary)** | −0.14 (−0.60) | −0.79 (−0.97) | 2 / 6 | 2 / 6 | +2.34 | −11.6 |
| −0.50 / −0.75 / −1.50 % | −0.29 … −0.14 | −0.94 … −0.81 | 2–3 / 5–6 | 1–2 / 6–7 | +2.20 … +2.32 | |
| same, only when ≥ +1 % up | +0.27 … +0.41 (−0.15 … 0.00) | −0.44 … −0.17 | 1–2 / 4–5 | 1–2 / 4–5 | +2.82 … +3.06 | |
| widened 0.3 pts below the entry premium | −0.44 | −0.41 | 1 / 8 | 3 / 6 | +2.56 | −14.8 |
| **widened 0.3 pts AND ≥ +1 % up** | 0.00 (no fire) | **+0.31 (+0.05)** | 0 / 3 | 2 / 1 | **+3.33** | **−11.6** |

The primary rule fires mostly in the first 4 minutes, on coins already deep under spot at the entry — the 75 % winners above — and cuts them. Frozen
bar: −0.14 · −0.60 · −0.79 · −0.97 → **NO CHANGE**.

## The one lead (post-hoc — chosen from 10 cells after seeing them; NOT a ship)
"The gap widens 0.3 points below where it was at entry while the trade is ≥ +1 % up → sell": 3 fires — **EDEN 12-21 −4.10 → +4.41 (min 59)**,
**OUSDT 12-16 −4.10 → +2.23 (min 164, the DL 768 / 772 case)**, RIVER 12-11 TP +6.00 → +1.24. Theory fit: futures sellers adding while we are up
(EDEN: OI +$1.25M with the gap widening to −1.23 %). It catches both give-backs that motivated the last three HT exit studies — which also makes it
in-sample twice over. 3 fires prove nothing.

## Verdict
Part A: no entry separator. Part B primary: NO CHANGE. The widening + in-profit cell deserves exactly one honest out-of-sample test: frozen as is
(0.30 pts, +1 % net, 5m closes) on the 336 backtest HT fills that never saw it, with the bar already frozen in the PREREG (Δ > 0 in BT 2025 and BT 2026,
> 0 without the best 3, day-block 95 % lower bound > 0). Operator decides whether to run it.

## Addendum — the lead's frozen backtest step (scripts/HT_PREMIUM_BT_2026-12-21.py, raw HT_PREMIUM_BT_2026-12-21_raw.md) → NO CHANGE
336 backtest HT fills (never used to pick the lead), 336 / 336 priced, walk parity 100 % same sign.

| set | N | before WR · %/fill | after WR · %/fill | Δ /fill | Δ w/o best | fires | stops saved (Σ) | TPs cut (Σ) | %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Master | 13 | 85 % · +4.45 | 85 % · +4.45 | 0.000 | 0.000 | 0 | – | – | +5.42 → +5.42 | 0.0 → 0.0 | 0.0 |
| Current batch | 32 | 59 % · +1.90 | 66 % · +2.21 | +0.315 | +0.051 (best 1) | 3 | 2 (+14.8) | 1 (−4.8) | +2.37 → +2.81 | −16.9 → −11.6 | −6.0 |
| Current batch w/o EDEN + OUSDT 12-16 | 30 | 63 % · +2.30 | 63 % · +2.14 | −0.159 | −0.164 | 1 | 0 | 1 (−4.8) | +2.81 → +2.61 | −11.6 | −6.0 |
| Backtest 2025 | 120 | 42 % · +0.15 | 48 % · +0.27 | +0.113 | −0.048 (best 3) | 13 | 6 (+35.5) | 7 (−21.9) | −0.02 → +0.05 | −50.8 → −39.0 | −12.0 |
| Backtest 2026 | 216 | 38 % · −0.22 | 43 % · −0.21 | +0.009 | −0.082 (best 3) | 22 | 9 (+52.5) | 13 (−50.6) | −0.38 → −0.35 | −84.8 → −81.9 | −18.0 |
| Backtest all | 336 | 40 % · −0.09 | 44 % · −0.04 | +0.046 | −0.014 (best 3) | 35 | 15 (+87.9) | 20 (−72.5) | −0.20 → −0.15 | −84.8 → −81.9 | −18.0 |

Frozen bar: Δ 2025 +0.113 pass · Δ 2026 +0.009 pass · w/o best 3 −0.014 FAIL · day-block 95 % lower −0.083 FAIL → **NO CHANGE**. The lead saves ≈ as many
points as it cuts (15 stops +87.9 vs 20 TPs −72.5); its whole real-fill gain is the two cases that motivated it.
