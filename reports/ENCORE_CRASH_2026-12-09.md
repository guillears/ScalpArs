# ENCORE_LONG × MARKET_CRASH guard — backtest before → after, and the 0.3 → 0.5 size question (2026-12-09)

Research only — no bot change. Scripts: `scripts/ENCORE_CRASH_2026-12-09_{build,macro,walk,eval}.py` · data: `reports/ENCORE_CRASH_2026-12-09_data/` ·
tables: `reports/ENCORE_CRASH_2026-12-09{,_parity,_years,_windows,_blocked}.csv`.

## Question
DL 693 armed the MARKET_CRASH long guard (no new WILLY / WILLY_HT / ENCORE long while BTC crashes). It had **no ENCORE backtest** (DL 693 blind spot:
"its 2021–26 trade files must be rebuilt"). ① What does the guard do to the ENCORE live-rule backtest? ② Does the result justify ENCORE size 0.3 → 0.5?

## Method
1. **Rebuilt the original pipeline, unchanged code.** `ENCORE_OOS_2026-12-01.py main()` (signals from the stored HT episode files → the +10 % re-buys,
   `enc_DEV_B` = 2025-01 → 2026-11-13, `enc_OOS_B` = 2021-12 → 2024-12), run through a wrapper that reads the shared 1m / funding cache
   (`reports/STATE_EXIT_2026-11-21_data`, nothing written there; 0 new days needed). Every ≥ $130M re-buy walked with the original exit code
   (`ENCORE_EXIT_2026-12-01.run`): **A5** = 5 × ATR(1h) trail, **today's exit** = cell `cvd_div@30` = A5 + the buyers-fade exit from +30 (DL 689).
   CHURN features (taker24h, vol24_7d) recomputed exactly as `HT_GOOD_COIN feats` on the same 9-day grid (0 missing).
2. **Cohort = live rule** (as `ENCORE_TRAIL_EVAL.one`): R ≥ 1 · ≥ $130M · CHURN skip (taker24h ≤ 0.503 ∧ vol24_7d > 1.613) · one position per coin.
3. **Crash state at each entry minute** = `services.market_crash.state()` itself (the live rule, DEFAULTS) on the rows the engine reads
   (1,000 BTC 1h · 60 ETH 1h · 400 BTC 1d, fapi, from 2019-09). Hourly windows: vectorised, checked against `state()` on all 2,007 ON + random hours → **0 mismatches**.
4. **After** = crash-state entries never open (the coin is free again; no extra fill appeared). DCR = (Π(1 + r_d))^(1/D) − 1 over every calendar day of the
   era, r_d = Σ fill % × X ÷ 100 on the close day; X = invest × 0.24375 × 5 → **0.366 (size 0.3)** / **0.609 (size 0.5)**. Closed trades only (no mark-to-market,
   no cap on concurrent positions). Kelly = p − (1 − p) / (avg win / avg loss), at the observed WR and at the one-sided 95 % Wilson floor.

## Parity (reference = reports/ENCORE_TRAIL_2026-12-03.csv and DL 689)

| era | exit | reference | rebuilt |
|---|---|---|---|
| 2025-26 | A5 | 109 · 33.0 % · +10.40 · w/o 3 +4.67 · DCR(X 1.5) +0.84 · DD −73.0 | **109 · 33.0 % · +10.40 · +4.67 · +0.84 · −73.0** (exact) |
| 2025-26 | A5 + fade | +11.65 · w/o 3 +6.40 · DCR +1.12 | **109 · 35.8 % · +11.65 · +6.40 · +1.12** (exact) |
| 2021-24 | A5 | 48 · 50 % · +6.52 · w/o 3 +3.29 · DCR +0.29 | **48 · 50 % · +6.52 · +3.29 · +0.29** (exact) |
| 2021-24 | A5 + fade | 48 · +6.76 · w/o 3 +3.36 | 48 · +6.76 · +3.36 on A5's one-per-coin set (exact; computed by hand, not by the committed eval); **49 · +6.78 · +3.45** when one-per-coin runs on the fade exit's own holds (one more fill freed). The tables below use the latter (the engine's behaviour). |

## Crash state, per year (BTC closed hours)

| year | ON hours | ON % | windows (gaps ≤ 6 h merged) |
|---|---|---|---|
| 2020 (from Apr, daily EMA200 warm-up) | 50 | 0.6 | 6 |
| 2021 | 109 | 1.2 | 14 |
| 2022 | 912 | 10.4 | 68 |
| 2023 | 13 | 0.2 | 2 |
| 2024 | 0 | 0 | 0 |
| 2025 (all Nov–Dec) | 59 | 0.7 | 6 |
| 2026 (to 12-09) | 264 | 3.2 | 28 |

2025-11 → 2026-12 = 34 windows, as DL 693. The ENCORE backtest ends 2026-11-13, so the 12-03 → 12-05 crash (and B28's two real ENCORE crash fills, −10.18) is NOT in it.

## Before → after (today's exit, live-rule cohort)

| era | case | N | WR | avg % | w/o best 1 | w/o best 3 | Σ % | longest losing streak | WR floor | breakeven WR | Kelly | Kelly @ floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2021-24 | before | 49 | 51.0 | +6.78 | +5.44 | +3.45 | +332 | 7 | 39.5 | 27.7 | 32.3 | 16.4 |
| 2021-24 | after | 45 | 51.1 | +6.69 | +5.22 | +3.03 | +301 | 7 | 39.1 | 27.7 | 32.3 | 15.8 |
| 2025-26 | before | 109 | 35.8 | +11.65 | +9.33 | +6.40 | +1,270 | 10 | 28.7 | 15.1 | 24.4 | 16.0 |
| 2025-26 | after | 106 | 36.8 | +12.27 | +9.90 | +6.88 | +1,301 | 10 | 29.5 | 15.0 | 25.7 | 17.1 |
| pooled | before | 158 | 40.5 | +10.14 | +8.54 | +6.52 | +1,602 | 10 | 34.3 | 18.3 | 27.1 | 19.5 |
| pooled | after | 151 | 41.1 | +10.61 | +8.93 | +6.82 | +1,602 | 10 | 34.7 | 18.0 | 28.1 | 20.3 |

| era | case | DCR %/day 0.3 | max DD 0.3 | worst day 0.3 | worst 24 h 0.3 | DCR %/day 0.5 | max DD 0.5 | worst day 0.5 | worst 24 h 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| 2021-24 (1,065 d) | before | +0.103 | −16.9 | −6.7 | −6.7 | +0.160 | −26.7 | −11.1 | −11.1 |
| 2021-24 | after | +0.092 | −16.9 | −3.7 | −3.7 | +0.144 | −26.7 | −6.2 | −6.2 |
| 2025-26 (686 d) | before | +0.513 | −25.6 | −7.4 | −7.6 | +0.736 | −39.4 | −12.3 | −12.6 |
| 2025-26 | after | +0.529 | −25.6 | −7.4 | −7.4 | +0.765 | −39.4 | −12.3 | −12.3 |
| pooled (1,753 d) | before | +0.26 | −29.2 | −7.4 | −7.6 | +0.39 | −44.2 | −12.3 | −12.6 |
| pooled | after | +0.26 | −29.2 | −7.4 | −7.4 | +0.39 | −44.2 | −12.3 | −12.3 |

**Blocked fills (7 in 4 crash windows):** 2 W of 7 · avg +0.09 % · Σ +0.6.
- 2021-24: 4 · 50 % · avg +7.85 — window 2022-06-30 (1 fill, +30.2) · window 2022-11-08 (FTX week, 3 fills: −10.0 / +19.4 / −8.2, Σ +1.2).
- 2025-26: 3 · 0 % · avg −10.27 — window 2026-02-04 (2 fills on the same coin, −10.3 / −10.5) · window 2026-02-24 (1 fill, −10.1).
- 1 of 4 windows losing in 2021-24, 2 of 2 in 2025-26. Window units: **4 observations** — far below any locked gate; the guard's effect on ENCORE is a coin-flip in size.

## What it means (plain English)
- The crash guard **barely touches ENCORE**: it would have stopped 7 of 158 trades in five years. In 2025-26 those were 3 straight stop-outs (small gain:
  +0.03 %/day at 0.5); in 2021-24 they were mixed, and blocking them cost a little (−0.016 %/day at 0.5). The pooled result is unchanged (Σ +1,602 both).
- It **does not change the worst drawdown at all** — the deep drawdowns are not crash trades. 2025-26's worst run is 2026-02-26 → 04-27: a string of ordinary
  −10 % stops in calm markets (none in the crash state); 2021-24's is 2024-05 → 2024-12. What the guard does cut is the worst SINGLE day / 24 h in 2021-24
  (−11.1 → −6.2 % at 0.5), i.e. it removes a clustered hit, not the slow bleed.
- The guard was built on B28 only (no ENCORE data), so this read is out-of-sample for ENCORE — but with 4 windows it is not evidence either way.

## The pre-stated bar for 0.5
| leg | 2021-24 | 2025-26 | pass? |
|---|---|---|---|
| max DD at 0.5 within ≈ −30 % | −26.7 % | **−39.4 %** (before and after) | **NO on 2025-26** |
| avg without the best 3 > 0 | +3.03 | +6.88 | yes |
| Kelly at the 95 % WR floor ≥ the 0.5 per-stop risk (10 % stop × 0.609 = 6.1 % of the account) | 15.8 % | 17.1 % | yes (2.6–2.8 × cover) |

**Verdict: 0.5 does not clear the pre-stated bar — the drawdown leg fails on 2025-26 (−39.4 %), and the crash guard does not move it.** The edge legs pass
comfortably. For reference, the same 2025-26 losing run costs −25.6 % at 0.3 and −32.8 % at 0.4 (computed by hand, re-checked by the review; the eval runs 0.3 and 0.5 only) (0.4 sits just outside "about −30 %").
Caveats: closed-trade drawdown only (open losses and concurrent ENCORE positions with WILLY / HT not modelled — the real account path is worse, not better);
paper-backtest costs (taker 0.05 + 0.10 slip, real funding) — no live ENCORE evidence yet; the 2025-26 era ends 2026-11-13 (before the December crash).
