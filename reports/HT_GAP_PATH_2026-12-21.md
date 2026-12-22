# HT_GAP_PATH 2026-12-21 — the gap's whole path in the trade (+ OI / flow / top traders) as an HT sell trigger → NO CHANGE

Pre-registration: reports/HT_GAP_PATH_2026-12-21_PREREG.md · script scripts/HT_GAP_PATH_2026-12-21.py · raw reports/HT_GAP_PATH_2026-12-21_raw.md.

## Question
Operator 12-21: "do not study just the gap, but yes the whole history of the gap within the trade, something that might indicate the trigger for selling,
like this case" (EDEN: gap −0.85 → −1.23 % next to the top while OI rose, aggressive buy ÷ sell 1.05 → 0.77).

## Method
381 HT fills (backtest 2025 120 = DESIGN, 2026 216 = HOLDOUT; real master 13 + batch 30; EDEN + OUSDT 12-16 apart), 380 with 5m metrics (OI $, top-trader
position ratio, taker buy ÷ sell). Every 5m close while the trade is open and ≥ +1 % net = a decision point (2,059; features 99–100 % covered).
Features: P&L now, drop from peak, gap level, gap change since entry / 15 / 30 min, new widest gap since entry, OI change 30 min / since entry,
taker ratio 15 min, top-trader change 30 min. Sell at the first point where a rule holds (taker + 0.10 slip); today's exit otherwise.

## Primary — the four theory rules ("futures sellers absorbing a rally"): all FAIL
| rule | DESIGN 2025 Δ | HOLDOUT 2026 Δ | REAL master Δ (fires) | REAL batch Δ (fires) | EDEN + OUSDT |
|---|---|---|---|---|---|
| A1 gap −0.2 in 30 min ∧ OI rising | +0.09 | −0.04 | +0.27 (2) | **−0.68 (6)** — all 6 were TP winners | +2.83 |
| A2 = A1 ∧ sellers aggressive | +0.10 | +0.06 | +0.40 (1) | **−0.50 (4)** — all 4 TP winners | 0 |
| A3 widest gap since entry ∧ OI up since entry | −0.02 | −0.16 | −0.13 (1) | −1.01 (8) | +3.16 |
| A4 gap −0.3 since entry ∧ OI up since entry | +0.07 | −0.05 | 0 (0) | −0.16 (1) | +3.16 |

On real batch fills the EDEN shape (gap widening while OI rises) fired 4–8 times, every time on a trade that went on to TP +6.

## Broad screen — 801 conditions (41 single + 760 pairs), thresholds frozen on 2025
Family-wise null (200 circular shifts): a condition needed > +0.435 %/fill on DESIGN → **0 survivors** (best +0.28).
The only consistent theme in the top 20 is the OPPOSITE of the theory: **OI falling over 30 min while top traders cut longs** (longs taking profit while we
are up) — DESIGN +0.28 (16 fires), HOLDOUT +0.36 (42), but REAL master −0.25 (1) and batch −0.12 (1). Screen output, below the null, real fills against it.

## Meaning
The gap path, alone or with OI and flow, does not mark the HT top: the EDEN shape (futures sellers adding into the rise) appears as often on trades that
then fill +6. This agrees with STATE_EXIT 11-21 (OI / flow states, 0 survivors) and DL 716 / 768 / 772.

## Verdict
NO CHANGE, no observe line from the primary rules. Open for the operator: the screen theme "OI falling + top traders cutting while up" held out of
sample in 2026 but is a screen pick below its null with 2 negative real fires — only worth a separately pre-registered OBSERVE line on new real fills.
