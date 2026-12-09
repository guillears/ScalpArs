# B28 batch review — 11-18 → 12-09 (exports 12-09 12:29 UTC) · summary (2026-12-09)

Research summary only. Bot changes from this review are their own entries: DL 692 (FLATBASE_HIGHER_HIGH OFF) · DL 693 (MARKET_CRASH long guard) ·
DL 694 (EXH_CROWDED_SHORTS). This file + DL 695 close the review. Macro context: `reports/BTC_MACRO_2026-12-09.md` (DL 691).

Scripts: `scripts/BATCH28_TODAY_STACK_2026-12-09.py` (+ `_SUMMARY`) re-price every fill on today's stack; `scripts/BATCH28_PORTFOLIO_2026-12-09.py`
prints the before / after, phase, sizing and clustering tables; the "as traded" row comes from `scripts/BATCH28_TODAY_STACK_2026-12-09_SUMMARY.py`, the watch lines from each sleeve's scout. The crash state here is the study definition (`BATCH28_CRASH_MULTI`, closed bars only), which the live `services/market_crash.state()` reproduces (DL 693 parity 707 h, 0 mismatches). Per-sleeve studies: `scripts/BATCH28_{FB_WL,HT,HT_BTC_BT,HT_CRASH2D,CRASH_STATE,CASCADE_STATE,CRASH_2D,CRASH_MULTI,REBOUND,
EXH_MACRO_PAIR,EXH_CROWDED_2D,EXH_COMBO,EXH_BEAR80_DEEP,EXH_2D_FULL,EXH_BTCHOT}_2026-12-09.py`. Inputs (local, not committed): the B28 exports
archived as `reports/BASELINE28_batch1117-1209_{orders,decisions}.csv` and `reports/BATCH28_REVIEW_2026-12-09_data/`.

Method: one size per sleeve (X = invest × 0.24375 × 5; EXH / DIST 0.5 · HT / WILLY 0.75 · FB 0.2 · ENCORE 0.3), today's exits, DCR over the 22
calendar days, max DD and worst day on the closed-fill path. "Before" = the filters live at the batch start re-applied; "after" = + DL 692 / 693 / 694.
**The after column is in-sample** (three rules built from this batch's losses) — apply the 30–50 % haircut to the gain from the three new rules (+2.89 %/day): ≈ +4.3 … +4.8 %/day; haircutting the whole +5.70 (the before row is partly in-sample too) gives ≈ +2.9 … +4.0. Read the lower range as the planning number.

## Whole book

| | fills | WR | avg % | account % | DCR | max DD |
|---|---|---|---|---|---|---|
| as traded | 134 | 45 % | −0.71 | −24 % | −1.42 %/day | −48.6 % |
| today's rules, before | 121 | 53 % | +0.67 | +73 % | +2.81 %/day | −30.5 % |
| **today's rules, after** | **103** | **61 %** | **+1.73** | **+134 %** | **+5.70 %/day** | **−11.1 %** |

## Per sleeve (before → after)

| sleeve | size | before | after | change |
|---|---|---|---|---|
| EXHAUSTION | 0.5 | 50 · 54 % · +0.80 · +0.95 %/day · DD −19.4 | 45 · 60 % · +1.44 · +1.69 %/day · DD −12.8 | CROWDED_SHORTS blocks 5 |
| DISTRIBUTION | 0.5 | 15 · 40 % · +0.68 · +0.22 %/day · DD −12.8 | same | crowded / crash / W-L all refuted — no change |
| WILLY_HT | 0.75 | 27 · 52 % · +1.16 · +1.09 %/day · DD −23.3 | 19 · 74 % · +3.32 · +2.50 %/day · DD −3.7 | MARKET_CRASH blocks 8 |
| WILLY | 0.75 | 10 · 80 % · +1.74 · +0.64 %/day · DD −6.3 | 4 · 100 % · +5.85 · +0.90 %/day · DD 0 | MARKET_CRASH blocks 6 (4 tiny W, 2 full stops) |
| FLATBASE | 0.2 | 15 · 53 % · −2.57 · −0.44 %/day · DD −10.3 | 18 · 61 % · −1.32 · −0.27 %/day · DD −8.1 | HH off re-admits 3 (Σ +14.8); still negative, paper |
| ENCORE | 0.3 | 4 · 25 % · +5.02 · +0.28 %/day · DD −7.5 | 2 · 50 % · +20.23 · +0.60 %/day · DD −3.7 | MARKET_CRASH blocks 2 stops |

## By BTC phase (fills · WR · avg · account %)

| phase | before | after |
|---|---|---|
| Slide 11-17 → 21 | 24 · 58 % · +1.21 · +28.6 % | 24 · 62 % · +1.59 · +33.6 % |
| Range 11-22 → 12-02 | 52 · 63 % · +1.86 · +66.6 % | 53 · 64 % · +1.92 · +67.8 % |
| Crash 12-03 → 05 | 21 · 43 % · −1.27 · −21.1 % | 9 · 67 % · +2.76 · +11.5 % |
| Rebound 12-05 → | 24 · 33 % · −0.76 · −1.0 % | 17 · 47 % · +0.81 · +20.9 % |

The gain sits in the crash and rebound; slide and range are almost untouched (the new rules do not trim normal trading).

## Watch lines (read at this review)

- **WILLY:** WILLY_GAP and WILLY_FAILED_SPIKE KEEP (frozen) · runner exit (DL 541) observing 5 / 10, Σ Δ +8.8 pts for the runner · size (DL 669)
  7 / 8 · 71 % · +2.10 · late joins (DL 366) 48 priced · 46 % · −1.02 (refusal right) · ADX55 1 / 15 · AVGDOWN 21 / 30 · R_NOMISS 2 / 15 ·
  MKTDIP 3 / 15 · hold-off gate (a) 🔴 on stale October days with an assumed account (noise) · **tooling: the Exit V2b (parity 83 % < 90 %) and
  TIMECAP (walker 5 / 27) scouts no longer reach a verdict — their replicas do not model the runner exit; scout fix queued, no trading change.**
- **ENCORE:** DL 677 revert 2 / 15 (−10.43) · DL 689 fade 0 / 5 · ENCORE130 / LOW / LOCK 0 / 30 after the 689 re-base · HT_ENCORE 10 / 30.

## Portfolio and sizing (after the new rules)

Real evidence = master on today's stack + B28; Kelly at the one-sided 95 % Wilson floor of the WR.

| sleeve | evidence N · WR (floor) vs breakeven | Kelly @ floor | one stop (account) | verdict |
|---|---|---|---|---|
| WILLY_HT | 32 · 78 % (64 %) vs 41 % | +0.40 | 3.8 % | keep 0.75 (2-year HT backtest −0.12 → do not raise) |
| WILLY | 28 · 93 % (81 %) vs 57 % | +0.55 | 2.9 % | keep 0.75 |
| EXHAUSTION | 45 · 60 % (48 %) vs 48 % | ≈ 0 on B28; ≈ +0.07 on the 1,876-trade backtest | 3.5 % | keep 0.5; capacity binds first |
| DISTRIBUTION | 15 · 40 % (22 %) vs 36 % | negative on 15 | 3.3 % | keep 0.5, do not raise |
| FLATBASE | 35 · 80 % (67 %) vs 69 % | negative | 2.7 % | paper at 0.2 |
| ENCORE | 2 fills | – | 3.7 % | keep 0.3 (below) |

Clustering: worst stop day 4 stops (11-19, −12.7 %); 7 days with ≥ 3 stops; ≤ 3 positions open at once; worst day after the new rules −11.1 % (11-25).
Capacity (reports/CAPACITY_2026-11-18): EXH keeps 75 % of its edge to ≈ $17k a ticket → it starts to bind at an account of ≈ $28k.

**ENCORE 0.3 → 0.5 (operator question):** rebuilt backtest with the crash guard, `reports/ENCORE_CRASH_2026-12-09.md` — exact parity; the guard
blocks 7 re-buys in 4 windows over five years (≈ +0.1 avg), the 2025-26 drawdown at 0.5 stays −39.4 % (a run of ordinary −10 stops, none in a crash
state) → the pre-stated bar fails on drawdown (0.4: −32.8 %). Keep 0.3; next read at 15 real ENCORE fills (DL 681).

## Outcome

No size change. Three rule changes (DL 692 · 693 · 694), all paper. The fresh out-of-sample count for each rule starts at its 12-09 deploy; B28 keeps
running (no paper reset) — the next export overlaps these and the master dedup key (opened_at, pair, direction) removes the overlap.
