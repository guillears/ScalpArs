# Addendum 5 to THEORY6 — ⑮ EXH entry on EXTREME negative coin funding — PRE-REGISTRATION (written 2026-12-14, BEFORE any outcome)

Operator 12-14 (MIRAUSDT review: coin funding +0.005 → −0.083 (08:00) → −0.028 (12:00) → −0.18 % (16:00), next estimate −0.91 %; EXH #161 at −0.12 % and
#165 at −0.45 % both stopped by squeezes): "yes pre-register and run it". Research only. Common rules = THEORY6 §1 (entry-filter expectancy bar on the
blocked cohort, same sign DESIGN / HOLDOUT, worse in ≥ 2 / 3 of half-years with ≥ 10 zone fills, worse-but-profitable = size information only, day /
episode units for the zone, one-size DCR X = 0.609). MIRA 12-14 = IN-SAMPLE, shown, never deciding.

## Prior-study check
DL 616 (every funding rule — entry skip / ½ size on adverse funding, budget, time stop, NET TP / SL — refuted on every sleeve) · DL 739 E4 (crowded COIN
shorts made EXH BETTER: +2.86 / +3.70 vs +0.52 / +0.42) · DL 627 (DIST squeeze fuel: not supported) · DL 694 (EXH_CROWDED_SHORTS = BTC funding < 0, armed).
NEW here: the EXTREME tail of the coin's own funding (a magnitude far beyond the medians those tests split at), read as squeeze risk.

## Theory
A deeply negative coin funding rate means shorts pay longs heavily — shorts are crowded and paying to stay in. Crowding alone helped EXH (E4: shorts are
often right on a deflating pump). But at the EXTREME the cost and the crowding turn into fuel: any bid forces short covering → a squeeze straight through
a 6 % stop. Prediction: EXH entries with coin funding ≤ −0.10 % per settlement are WORSE (squeezed), and worse still ≤ −0.25 %.

## Variable (known at entry)
F = the coin's LAST SETTLED funding rate before the EXH signal (fapi fundingRate history; per settlement, whatever the interval). Real fills: the stamp
entry_funding_rate is the premiumIndex ESTIMATE at entry — shown beside F, F decides. Zones (round, fixed): **≤ −0.10 %** (main) · **≤ −0.25 %**
(sensitivity, reported). Also reported, not decisive: F normalised per 8 h (× 8 ÷ interval hours) at the same cuts.
Pass bar as §1 on the main zone, two-sided 95 % day-block CI (one hypothesis).

## Data
EXH backtest: the 1,672 kept fills (THEORY6 cohort; today's TP 7 exit w7) — F from the public fundingRate history per pair (cached; ≤ 1,200 weight / min).
Real: every closed EXH fill 11-18 → latest export (scalpars_orders_paper_2026-12-14_16-58-15.csv or newer), today's stack. Order: batch first, then backtest.
