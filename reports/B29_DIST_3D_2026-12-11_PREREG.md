# B29 — DIST 2D / 3D theory hypotheses + exhaustive 3D screen — PRE-REGISTRATION (2026-12-11)

Written BEFORE any outcome of the cells below was computed. Only DESIGN-half variable quantiles (no P&L) were looked at to fix the cuts.
Research only, no bot change. Operator: "we must do something with Dist! check which 2D or 3D you didn't check … Theory first."

## 0 · Data and frame (fixed)

- Backtest = `reports/DIST_WL_2026-11-18_trades.csv.gz` restricted to the 1,493 fills kept on today's stack (RSI1h ≥ 74.07 minus the
  DL 651 crash-funding blocks) = `reports/B29_DIST_WL_2026-12-11_data/backtest_kept_ids.csv` (pair, entry_ms).
- Outcome = `net_LIVE` (Exit B at today's costs: TP min(20×ATR, 10), SL min(1.5×ATR, 6), 24 h). One size X = 0.5 × 0.24375 × 5 = 0.609
  (account % per 1 % of fill move).
- DESIGN = entry < 2025-07-01 (553 fills) · HOLDOUT = ≥ 2025-07-01 (940). Cuts are fixed from DESIGN quantiles or from earlier frozen
  cuts (DL 639 bar-return buckets). NOTHING is fitted on HOLDOUT.
- Real check = the 17 real kept DIST fills of B29 (`reports/B29_DIST_WL_2026-12-11_data/kept_fills_summary.csv`), stamps from
  `exports_archive/scalpars_orders_paper_2026-12-11_13-20-11.csv`; variables not stamped live are rebuilt from public Binance klines /
  OI history where cheap, else marked n/a. A 3D split on 17 fills is illustrative only.

## 1 · What a DIST short is

DIST shorts a coin that pumped (FRENZY spike ≤ 72 h earlier) when a high-volume red 15m candle prints while top traders cut longs and the
1h RSI is still ≥ 74: the thesis is that late buyers are being distributed into, and the pump unwinds toward its base. It earns when the
unwind runs 10 % (or 20 × ATR) inside 24 h before a 1.5 × ATR (≤ 6 %) stop.

## 2 · How it loses (mechanisms) and the measurable conjunction for each

Prior knowledge disclosed (from DL 602 / 627 / 639 / 651 / 687 / 688): single crowding variables lean the "wrong" way (low funding WON);
SMALL red candle (> −3 %) is weaker but positive (+0.64); thin coin weaker but positive; RSI1h ≥ 95 weak in 2026 only; crash × longs-paying
is already armed. None of the conjunctions below was tested before (602 = blind median-quadrant 2D only; 639 = big-red × one variable).

| # | mechanism | conjunction (cell) — cuts FIXED | predicted |
|---|---|---|---|
| H1 | **squeeze fuel** — shorts already crowded, new money still entering, coin still overbought → forced buy-in | `fund_last < 0` ∧ `oi_chg1h > 32.87` (DESIGN median) ∧ `rsi1h > 81.86` (DESIGN median) | WORSE |
| H2 | **re-accumulation** — 1h trend still steep, the red bar is a small low-volume pause, not distribution | `gap1h > 4.29` (DESIGN upper tercile, EMA13−EMA50 1h %) ∧ `vmult15 ≤ 7.02` (DESIGN median) ∧ `bar_ret_pct > −3.0` (DL 639 SMALL) | WORSE |
| H3 | **market lift** — BTC rising on 1h and 4h with a broad up market → every alt bid (MARKET-WIDE → DAY units) | `btc_ret1h > 0` ∧ `btc_ret4h > 0` ∧ `breadth > 0.687` (DESIGN median, share of the spike universe up 24 h) | WORSE |
| H4 | **thin coin** — little money, big ATR, a small red bar is noise; one buyer squeezes it | `vol24 ≤ 41.8 M` (DESIGN lower tercile) ∧ `atr15_pct > 2.841` (DESIGN upper tercile) ∧ `bar_ret_pct > −3.0` | WORSE |
| H5 | **downside used up** — already far off the peak and close to the base → the TP needs a break of support; a bounce from support stops it | `dd_peak_pct ≤ −6.80` (DESIGN lower tercile) ∧ `dist_base_pct ≤ 17.75` (DESIGN lower tercile) | WORSE |
| H6 | **still in the pump (too early)** — minutes after the spike, 1h return still huge, RSI high → momentum phase, not distribution | `hrs_since_spike ≤ 0.401` (DESIGN lower tercile) ∧ `ret1h_pct > 10.39` (DESIGN upper tercile) ∧ `rsi1h > 81.86` | WORSE |
| H7 | **young coin, shorts crowded** — short list history (less spot float / thin borrow), accounts already short-leaning, shorts paying | `list_age_d ≤ 177.9` (DESIGN lower tercile) ∧ `top_acct_ls ≤ 1.237` (DESIGN lower tercile) ∧ `fund_last < 0` | WORSE |
| H8 | **genuine distribution (winner, size side)** — very big red bar closing at its low while top traders cut | `bar_ret_pct ≤ −7.1` (DL 639 VERY BIG) ∧ `close_pos15 ≤ 0.136` (DESIGN lower tercile) ∧ `top_pos_chg4h < 0` | BETTER |

Each cell is compared with the REST of the kept fills on which all its variables are scored (unscored ≠ rest).

## 3 · Reads (per hypothesis, no fitting)

- DESIGN and HOLDOUT separately, and per half-year: N · WR · avg % · Σ %, cell vs rest Δ, day-block bootstrap 95 % CI of the cell mean and of Δ.
- Family null for the 8 hypotheses: day-block circular shift of the outcome (time-sorted, within era), 2,000 shifts, max one-sided t in the
  predicted direction → family 95 % threshold (DESIGN and HOLDOUT separately).
- Locked EXPECTANCY bar (Pattern C → filter), on HOLDOUT and on ALL: ① WR < DIST breakeven ≈ 35.4 % (B29 real) / 35.6 % (backtest frozen) ·
  ② avg < 0 with ≥ 95 % confidence, day-clustered bootstrap · ③ ≥ 8 distinct days, no single day or pair ≥ 50 % of the cohort loss ·
  ④ N ≥ 15. Then a 30–50 % in-sample haircut.
- DCR before → after (blocking the cell), one size X, entry day as the booking day (backtest has no exit time; DIST holds ≤ 24 h),
  every calendar day of the era; same on the 17 real fills (11-18 → 12-11, close day).
- Verdict per hypothesis: FILTER (passes the bar on HOLDOUT, consistent on DESIGN) · SIZE signal (cell profitable but reliably worse /
  better) · OBSERVE (direction-consistent, fails confidence) · NOTHING.

## 4 · Exhaustive 3D screen (blind, after the theory reads)

- Variables: every entry-time numeric column of the backtest file (outcome / exit / gate-trace / trigger-constant columns excluded —
  list in the script), plus `dd30` (BTC close vs its 30-day high, from the local BTC 1d file), weekday and hour. Binary sign variables
  where the column is a sign/flag.
- Bins: DESIGN median (2 bins) for EVERY triple of distinct variables (all C(V, 3) triples × 8 octants), and a secondary DESIGN-tercile
  pass on the 2D level (pairs × 9 cells) for the parent read.
- Cell statistic: Welch t of the cell mean vs the scored rest, in DESIGN and in HOLDOUT separately.
- **Consistent survivor (fixed):** n_DESIGN ≥ 15 ∧ n_HOLDOUT ≥ 30 ∧ (t_D ≤ −2 ∧ t_H ≤ −2) [loser] or (t_D ≥ +2 ∧ t_H ≥ +2) [winner].
  Filter-grade loser additionally: HOLDOUT cell avg < 0.
- Null: the same screen on 200 day-block circular shifts of the outcome (within era) → distribution of the survivor COUNT and of the
  max min(|t_D|, |t_H|); observed count vs null mean / 95th pct / p.
- Market-wide variables (btc_*, breadth, frz_*, n_flagged, dd30, weekday, hour) count in DAY units: survivors are re-read with the
  day-clustered bootstrap and their distinct-day count.
- A 3D survivor is reported with its best 2D parent so a 3D cell that only restates a 2D (or 1D) effect is visible.
- Survivors only: the 17 real fills — how many sit in the cell, and their direction. Stated: N 17 cannot confirm or refute a 3D cell.

## Addendum (after the first 3-shift smoke run of §4, before the full 500-shift null)

The smoke run showed survivor counts above a (too small) null but no single cell above the family-wise strength. Two statistics were
ADDED to tell an inherited 1D / 2D effect from a genuine 3-way one; both run on the same day-block-shift null and are not used to pick cells:
- **interaction survivor** = a consistent survivor whose cell also beats EACH of its 3 siblings (one variable flipped, same scored triple)
  with |t| ≥ 1.5 in the cell's direction in BOTH eras ("every one of the three variables is needed");
- **DESIGN-select → HOLDOUT-confirm**: cells with |t_D| ≥ 3 picked on DESIGN alone; share confirmed on HOLDOUT (same sign, |t_H| ≥ 2).
Shift count raised from the planned 200 to 500 (the 200-shift count tails were unstable). The 8 theory hypotheses were not changed.
Real-fill variables were extended (rsi5 / rsi15 / ATR 1h / range15 / OI 15m · 4h / global L/S / 4h return, rebuilt from public data with
the backtest builder's own TA functions) so the survivors could be placed on the 17 real fills.
