# EXH / NOSPOT — no short after BTC already dropped ≥ 5 % in 24 h? (pre-registered 2026-12-17, before any number below is computed)

Operator, after FF (EXH #176) and O (NOSPOT #178) were stopped at the 12-16 BTC low: "three of them entered quite after the crash … maybe late" → "yes pre-register and run it, theory first".

## Prior study check

| DL | what | verdict | what is NEW here |
|---|---|---|---|
| 763 (12-15) | NOSPOT + EXH pause in the DAILY bear crash (1d EMA50 < EMA200 ∧ ≤ −20 % under the 30-day high) | FAIL, no change | that is a weeks-long state; this is the INTRADAY drop (hours) |
| 760 / 761 (12-14) | block EXH / NOSPOT when daily drawdown ≤ −20 % ∧ BTC 5m RSI ≥ 60 (a bounce inside the crash) | armed | that is BTC bouncing; this is BTC still down at its low |
| 694 (12-09) | market REBOUND state for shorts | refuted — rebound shorts do better | opposite state |
| 693 (12-09) | MARKET_CRASH guard, leg ① = BTC 1h close ≥ 5 % under its 24 h high | armed, LONGS only | never tested on shorts |
| 753 ⑨ (12-14) | exit shorts when BTC rises 1 % | FAIL | exit, not entry |

The −5 % cut is the existing MARKET_CRASH leg ① (round, frozen 12-09), but the question was prompted by an exploratory look at the same backtest on 12-16 (EXH ≥ 5 % zone 30 · 33 % · −1.35). The luck leg below is there because of that look.

## Theory (written first)

EXH / NOSPOT short a pumped coin whose buyers ran out. After BTC has already fallen ≥ 5 % inside a day, the alt market is flushed: late longs are liquidated, shorts are crowded, funding is low or negative and the order books are thin. A new short here is the LAST seller. The coin's own move is then driven by short covering: any BTC pause or bounce squeezes the thin pumped coin up through the stop (FF +8 % in 30 min while BTC sat flat at its low).
- **Block case (theory true):** in the zone, stops are MORE frequent and FASTER (median minutes entry → stop shorter than outside); damage deeper at ≤ −8 % than at −5 … −8 %.
- **Keep case:** a crashing market keeps pulling alts down; exhausted pumps give back more; TP rate in the zone ≥ outside.
- **Control (information only):** DIST shorts a red distribution candle with 5× volume — it sells WITH the flush, so theory expects no damage there.

## State (frozen)

ZONE = at the entry minute, the last CLOSED BTCUSDT 1h close (fapi) ≤ −5 % under the max high of the last 24 closed 1h bars.

## Rule tested (one per sleeve, frozen)

**B: no new EXHAUSTION_SHORT / NOSPOT_SHORT entry while ZONE is on.** Judged per sleeve separately (each sleeve its own verdict).

## Data

- EXH: the 1,672 kept fills on today's stack (THEORY6_ADD1 bt_exh × B29 bt_tp_state, net = `w7` = today's TP 7 exit) minus the DL 760 zone — the exact DL 763 cohort (scripts/EXH_CRASH_PAUSE_2026-12-15.py loader).
- NOSPOT: NOSPOT_SLEEVE2 bt_trades.pkl at today's rule (vd ≥ 0.9685 ∧ glA_chg1h ≥ 0) minus the DL 761 zone, net = today's EXH exit after modelled costs — the exact DL 763 cohort.
- DIST control: THEORY6 bt_dist (1,493, `base_1m`).
- One size X per sleeve (as DL 763). DCR over every calendar day of the span (booked on the entry day for EXH, as DL 760 / 763; NOSPOT on the exit day).
- Real fills: B30 today's stack (today_stack.csv) + closed fills of the newest export after it (DL 760 / 761 zones re-applied), zone computed from the same BTC 1h read. In-sample to this question (FF / O prompted it) — reported, decisive only as "does not contradict".

## Verdict — a market-wide state → DAY units (WINDOW-UNITS rule)

FILTER CANDIDATE (operator decides) for a sleeve only if ALL:
1. Zone N ≥ 15 on ≥ 8 distinct days; no single day and no single coin carries ≥ 50 % of the zone's loss.
2. Expectancy bar: zone WR < the sleeve's breakeven WR (|avg loss| ÷ (avg win + |avg loss|) on its kept fills) AND zone mean < 0 at 95 % (one-sided day-block bootstrap upper bound < 0).
3. Sleeve alone, one size: DCR after ≥ before AND max DD not worse.
4. Half-years: zone mean < outside mean in ≥ 2/3 of the half-years holding ≥ 3 zone fills.
5. Luck: day-block label permutation (zone days shuffled among all fill days, 2,000×) — p(zone mean ≤ observed) < 0.05; AND the info cuts −4 / −6 / −7 % all show zone mean < outside mean (no knife edge).
6. Real fills do not contradict: the real zone cohort is NOT positive with an 80 % day-block lower bound > 0.
Else → NO CHANGE. A sleeve failing only on leg 2's confidence becomes an observe line with this frozen cut (operator decides).
Reported beside, never decisive: theory predictions (stop rate, median minutes to stop, TP rate), depth split −5 … −8 vs ≤ −8, DIST control, shared book.

## Addendum 1 (pre-commit deep review, no verdict change)

Leg 5's first null used every fill on a shuffled zone day while the observed statistic uses only the zone fills (EXH: 50 fills on zone days, 27 in the zone) → too narrow, p overstated. Corrected null: each zone day is moved onto a random fill day and keeps its zone COUNT (mean of that many fills of the target day). The DL 760 / 761 re-check on fills newer than B30 now reads fresh BTC daily klines (the shared cache ended 12-14).
