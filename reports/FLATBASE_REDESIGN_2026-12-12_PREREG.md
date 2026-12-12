# FLATBASE_SHORT redesign — PRE-REGISTRATION (2026-12-12, written before any outcome of this study was computed)

Research only. No bot, config, filter, exit or size change. Operator 12-12: "We still need to solve DIST and FLATBASE … maybe flatbase we should redefine the SL and TP levels too, besides entry."

## Prior-study check (what is already answered, what is new)

| topic | where | verdict (exit era) | new here? |
|---|---|---|---|
| Fixed TP / stop grid (TP 4–10, stop 4–12, 24/48/72 h) | DL 603 (price TP, funding stop era) · FB_TP_GRID 11-21 · DL 679 (FBX +8/−15, +6/−10, +8/−12, net TP era) | no change; +10 stop optimal, 72 h beats 24/48; TP6 = observe (DL 604) | only as context, re-walked on TODAY's 610-fill stack incl. the batch days |
| Lower TP on the 40 real fills; quick TP | B29_FB_WL §8, §9 · DL 721 | refuted / observe | no |
| **Volatility-scaled TP / stop (ATR multiples)** | grep DL / reports: never run on Flatbase (EXH has min(k×ATR, cap) since DL 578/579) | — | **NEW** |
| BTC crash zone (dd30 ≤ −20) as a block | DL 652 (operator rejected), DL 704, B29_SHORT_CRASH_PAUSE (observe, DL 724) | refuted outside this batch | re-read only for completeness |
| BTC 1d EMA50 vs EMA200 **at sign granularity alone**; dd30 ≤ −10; **breadth** as an on/off switch in DAY / EPISODE units | crash-pause read the 2×2 cells; 3D H5 used breadth as one leg of a 3D | not run as a switch | **NEW** (switch reads) |
| OI 4h / 24h change, OI value, top-trader pos / acct L/S, global acct L/S, taker L/S (levels) | DL 652 (2D inside crash), B29_FB_3D exhaustive 3D on 545 (aligned read) | null | re-read in 1D as context only; counted in the family |
| **OI ÷ 24 h quote volume; 1 h and 4 h CHANGES of top-trader / global L/S** | never | — | **NEW** |
| Uniform-degradation test (sleeve-kill ③) on the batch days | not run for Flatbase | — | **NEW** |

## Data (fixed)

- **Backtest (BT):** reports/B29_FB_PARITY_2026-12-11_data/backtest_extended.csv `mode == TODAY` (HH off, NEAR_BASE > 2.09, FUNDING_ABOVE_BASE, confirm close, 72 h net TP / +10 price stop / real funding), exit why ∈ {TP, STOP, TIME}.
- **Real:** reports/B29_FB_WL_2026-12-11_data/cohort.csv — master 20 (17 modelled confirm entries + 3 HH re-admits) and batch 20 (17 kept real + 3 HH shadows). The 12-12 export adds no Flatbase fill after UMA 12-11 (checked: 18 closed, last opened 12-11 00:00).
- **Prices:** futures 5m from the parity chain's sources (W.SRC + the parity k5m tail); funding = the parity fund_table (real settlements). Never spot.
- **Pricer:** a replica of `FUNDING_STUDY_ALL_2026-11-21_bt.walk_all` core(net_tp=True, net_sl=False) = today's exit (NTP_PSL) with per-fill TP / stop / hold. Validation gate: at TP 5 / stop 10 / 72 h it must reproduce `net` of every BT row and of every real row (|Δ| ≤ 0.02 pt on ≥ 98 %), else the study stops.
- **Blocks:** ALL · DESIGN = entries < 2026-01-01 · HOLDOUT = ≥ 2026-01-01 (as B29_FB_3D) · PRE-BATCH < 2026-11-18 · BATCH DAYS ≥ 2026-11-18 · half-years 2024-H1 … 2026-H2.
- **One size:** X = 0.24375 (notional ÷ equity at 0.2 × 5×, as B29_FB_WL / 3D); DCR-cal over every calendar day of the block, P&L on the exit day; max DD and worst day of the compounded curve.
- **Breakeven WR** = |avg loss| ÷ (avg win + |avg loss|); **Wilson one-sided 95 % floor**; **Kelly** f = p − (1 − p) ÷ (avg win ÷ |avg loss|) at the observed WR and at the floor.

## ① Regime as an on/off switch (sleeve-kill checklist ②: SIGN first, then buckets)

Theory. A Flatbase short sells a pumped coin that has gone flat. It needs (a) the pump's buyers to give up and (b) no market tide lifting all coins. In a BTC daily bull (EMA50 > EMA200) pumps fade into a rising but selective tape: weak alts mean-revert. In a deep bear / crash the market is already flushed: bases form near capitulation lows, shorts are crowded, relief rallies squeeze everything together → the short loses more. Breadth < 50 % (most coins down over 24 h) = an oversold tape prone to broad bounces → predicted worse; breadth > 70 % = a lifting tide → also predicted worse (theory ambiguous, so both tails are read).

Variables (all at entry, read without look-ahead): S1 `bull1d` (BTC last closed 1d EMA50 > EMA200) · S2 dd30 ≤ −10 · S3 dd30 ≤ −20 · S4 breadth (share of the universe with a positive 24 h return) < 50 %; buckets: dd30 {> −10, −10…−20, ≤ −20}, breadth {< 30, 30–50, 50–70, ≥ 70}. Breadth is recomputed from the 5m caches and validated against the stamped `breadth_pos24` of the 545 (corr ≥ 0.9 required).

Units: DAY (UTC day of entry) and EPISODE (runs of switch-on days merged over gaps ≤ 3 days). A switch is a removal case only if the OFF cohort fails the locked expectancy bar: WR < breakeven WR · avg < 0 with 95 % confidence by an EPISODE-clustered bootstrap · ≥ 8 episodes, none ≥ 50 % of the cohort loss · N ≥ 15 — AND the one-size DCR improves in ≥ 2 of 3 half-years where it blocks fills, and on DESIGN and HOLDOUT. Batch-day effects are in-sample (30–50 % haircut).

## ② Entry variables never tested on FB (theory, expected LOSER side frozen here)

Read from the data.binance.vision daily metrics (aligned: rows ≤ entry − 5 min; missing files fetched from the public archive, 0 API weight).

| var | theory | predicted loser side |
|---|---|---|
| `oi_to_vol` = OI value ÷ 24 h quote volume (5m qvol) | high = leveraged positions parked relative to turnover; after a pump these are trapped longs that must unwind → fuel for the short | LOW |
| `glob_ls_d1h`, `glob_ls_d4h` (global account L/S change) | crowd adding longs into the breakdown = dip buyers to be liquidated (NOSPOT keep rule, DL 727); crowd turning short = crowded shorts → squeeze | change < 0 |
| `top_pos_ls_d1h`, `top_pos_ls_d4h` (top-trader position L/S change) | smart money adding longs at the base = the base holds | change > 0 |
| `top_acct_ls_d1h`, `top_acct_ls_d4h` | as above, account count | change > 0 |
| context (prior null, re-read): `oi_chg_4h`, `oi_chg_24h`, `top_pos_ls`, `top_acct_ls`, `glob_ls`, `taker_ls` | OI rising into a breakdown = new shorts (squeeze fuel); low global L/S = crowded shorts | OI change high · glob_ls low |

Tests: each variable at SIGN (changes) / median / terciles, both directions reported. Statistic: cohort avg − rest avg (net %, BT). Family null: 2,000 label shuffles, max |Δ| over the whole family → family p. A pass needs family p < 0.05 AND the predicted side AND the same sign in DESIGN and HOLDOUT AND the locked expectancy bar on the blocked cohort (N ≥ 15, ≥ 8 days, WR < breakeven, avg < 0 at 95 % day-clustered). Real 40: direction cross-check only.

## ③ Exit redesign (judged on the fills the entry side keeps; if no entry filter passes = today's 610)

Theory. Today's levels are fixed in %: +5 net TP, +10 price stop. Post-pump coins differ 3–5× in noise. On a hot coin (15m ATR 3 %) a +10 % stop is ~3 ATR = inside the noise → noise stops; on a quiet coin (ATR 0.8 %) +10 % is 12 ATR = a regime change, held far too long, and +5 % is far away. Volatility-scaled levels should (i) stop fewer hot-coin winners, (ii) cut quiet-coin losers earlier, (iii) take profit where the coin's own noise makes it likely. Prediction: ATR-scaled cells improve per-fill net AND reduce the loss per stop, both halves.

(a) **ATR cells (the test):** ATR = Wilder ATR(14) of the last closed 15m bar ≤ entry, ÷ entry price (the EXH engine convention) — primary; 1 h ATR(14) — secondary. TP = a × ATR, stop = b × ATR, a ∈ {4, 6, 8, 10}, b ∈ {3, 4, 6, 8}; variant CAP (TP ≤ 5, stop ≤ 10 = never wider than today) and NOCAP. 2 ATR × 16 × 2 = 64 cells, 72 h.
(b) **Fixed grid (context only, DL 603 covered it):** TP {4, 5, 6, 8} × stop {6, 8, 10, 12} × hold {24, 48, 72} = 48 cells.
(c) **Levels by BTC regime** only if ① shows the regime matters (a switch passes, or bull vs bear differs with day-bootstrap p < 0.05 on ALL and the same sign in DESIGN and HOLDOUT).

Costs: the walk = today's FB walk (net TP moves out by funding paid, price-only stop, stop first on a bar touching both, TP needs a 0.05 % trade-through, entry 0.05, maker 0.02, taker 0.05 + 0.10 slip on stop / time exits, real funding).

Pass legs for an exit cell (all required): paired Δ/fill vs today > 0 on ALL with a 95 % day-block bootstrap lower bound > 0 · Δ > 0 on DESIGN and on HOLDOUT · ≥ 4 of 6 half-years Δ > 0 · family p < 0.05 (max-statistic over all 112 cells, day-block sign-flip null) · Δ > 0 without the best 5 % of fills · one-size DCR ALL better and max DD not worse by > 2 pts. Stop-width reads split the today-STOPPED cohort into saved (stop not hit under the new level, result) vs deeper (stopped anyway, extra loss); fills today did not stop must show Δ = 0 when only the stop moves wider (replica check). Master and batch: before → after shown; the batch is in-sample (30–50 % haircut on any gain) and never decides.

## ④ Every candidate (whether it passes or not, the top cells are shown)

before → after on BT (ALL / DESIGN / HOLDOUT / half-years), master and batch: N · WR · avg · total % · one-size DCR · max DD · worst day · breakeven WR vs Wilson floor · Kelly at the floor.

## ⑤ Verdict rule (frozen)

- A regime switch / entry filter / exit cell that passes every leg above → a CANDIDATE for the operator (observe-first per CLAUDE.md, alert-only).
- Nothing passes → state that plainly; if the evidence says Flatbase has no edge outside bull markets, list the sleeve-kill checklist items ①–④ run and their outcome, propose nothing automatic.
- Sleeve-kill ③ uniform-degradation: on the BT batch days vs pre-batch, compare every cohort split (dist_base, funding, turnover, ATR tercile, hold) — all cohorts worse together = an unmeasured regime variable.
