# HT_TP_REJECT 2026-12-21 — sell HT after three failed tries just under the TP → NO CHANGE

Pre-registration: reports/HT_TP_REJECT_2026-12-21_PREREG.md (written before any number) · script scripts/HT_TP_REJECT_2026-12-21.py · raw tables reports/HT_TP_REJECT_2026-12-21_raw.md.

## Question
EDENUSDT HT 12-21: entry 0.069698 (06:30 UTC), one-minute high +5.87 % at 07:26, three more tries in the +5.4 … +5.7 % zone (07:46, 07:56), TP 0.19 % away
never filled, BTC −1.3 % from 08:14, stopped at 09:56 (−3.65 % booked). Operator: something during the trade should have marked +5.78 % as the peak.

## Prior (not repeated)
Near-TP lock DL 676 (FAIL) · stall exits HT_THEORY_EXIT 11-21 (FAIL) · BTC / funding / OI / taker states STATE_EXIT 11-21 (0 survivors) · Route B DL 716 ·
one-minute shock DL 768 · crowded pause DL 772 (all FAIL). New: counting repeated rejections just under the TP.

## Method
Today's exit walked on 1m (HT_DELAY walker, parity 98 % same sign vs booked on 44 real fills). Rule: band = high ≥ +5.5 % and below the TP; a try = a run of band
bars; on the end of the 3rd try, ≥ 20 min after the 1st, sell at that bar's close (taker + 0.10 % slip). Real 44 (master 13 + batch 31) + backtest 336
(2025 120 · 2026 216); EDEN shown apart, in no leg.

## Result

| set | N | today %/fill | rule %/fill | fires | saved / cut | DCR %/day today → rule |
|---|---|---|---|---|---|---|
| master | 13 | +4.37 | +4.37 | 0 | – | +5.33 → +5.33 |
| batch | 31 | +2.34 | +2.34 | 0 | – | +2.95 → +2.95 |
| BT 2025 | 120 | +0.07 | +0.07 | 0 | – | −0.07 → −0.07 |
| BT 2026 | 216 | −0.26 | −0.28 | 2 | 0 / 2 (EVAA 09-20, ON 11-10 — both went on to TP) | −0.42 → −0.44 |
| EDEN (motivating) | 1 | −4.20 | +4.57 | 1 | 1 / 0 | — |

Frozen bar: 0 / 7 legs (2 backtest fires < 5; Δ 2025 0.000, 2026 −0.024, real 0.000; day-boot 95 % lower −0.039) → **NO CHANGE**.

**Base rate — the core finding.** Fills whose high reached +5.5 % without the TP: real 16 → 15 TP, 1 stop; backtest 58 → 50 TP, 8 stops.
**88 % of HT trades that get this close go on to fill the TP.** Three separate failed tries are rare (real 1, backtest 7) and 5 of those 8 still filled.
Sensitivity (18 cells, never decides): no cell is positive on both backtest years; the looser ones (2 tries, no span) fire 13–15 times and lose in 2026.

## Meaning
EDEN's pattern is real but almost unique: across 380 HT trades the same three-rejections shape appeared twice more, and both times the TP filled.
Once an HT trade is within 0.5 % of the TP, holding for the TP is right 7 times out of 8, and the eighth costs one stop. No signal inside the trade
separates EDEN from the seven, here or in the six prior exit studies. EDEN cost one stop; a rule built on it would have cost two TPs.

## Verdict
NO CHANGE. No observe line (fires ≈ twice a year in the backtest — it would never reach a decision). Re-open only if real fills show ≥ 3 more
near-miss stops (high ≥ +5.5 %, then stop). Count today: real fills 1 in the cohort + EDEN = 2 (OUSDT 12-17 peaked only +3.5 %; WOO's +5.98 went on to TP).
