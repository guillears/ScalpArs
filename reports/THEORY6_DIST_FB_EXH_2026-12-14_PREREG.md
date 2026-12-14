# Six theory studies — DIST · FLATBASE · EXH — PRE-REGISTRATION (written 2026-12-14, BEFORE any outcome of these tests was computed)

Operator 2026-12-14: "still not comfortable with flatbase and DIST — for sure there must be a filter in flatbase, and in DIST maybe a different
exit strategy" · "same with EXH, too many trades, but a lot of variability" · "yes pre-register them". Research only; nothing here changes the bot.
Run at the NEXT full batch review (reports/NEXT_BATCH_REVIEW_PLAN.md focus item 15). Every definition, cut and pass rule below is frozen by
this file; a later change is a NEW pre-registration with its own date, never an edit here.

## 0 · Prior-study check (CLAUDE.md, DL 623) — why these six are new

| sleeve | already refuted (DL) | new here |
|---|---|---|
| DIST exits | TP 4 / 5 / 7 / 8, by state, higher TP (728–733) · BE, trail, quick TP, 4 h / 12 h time stops, 4 % / 8 % stops (752, tick parity) · order-flow T1–T3 (746) | an exit keyed to the TRADE'S THESIS (the signal candle reclaimed), not to a price distance or a timer |
| FLATBASE entry | regime / breadth switches, OI / long-short, ATR + fixed exits (750) · 1D / 2D / 3D screens (726) · falling base, entry timing (649) · FBX_RISK (679) · crash × FB (704) | ② book depth at entry · ③ price vs the spike VWAP at the 4 h confirm close · ④ in-trade order flow (Route B never run on Flatbase) |
| EXH | W/L screens (735, 752), lower TP / lock / BE (726, 732), BTC-momentum split (752) | ⑤ thesis-invalidation exit · ⑥ same-window stop clustering + size by edge |

## 1 · Common rules (all six)

- **Cohorts, each reported apart:** ① the current batch at the review (fills on that day's today's stack, B30-style builder
  scripts/B30_TODAY_STACK_2026-12-14.py re-run on the new export) · ② master per batch where the sleeve has one (Flatbase: the DL 723 pin +
  later batches) · ③ the backtest (DIST: the 1,493 kept, reports/TP4_EXH_DIST_2026-12-12_data/dist_backtest.csv; EXH: 1,830
  reports/B29_EXH_WL_2026-12-11_data/bt_tp_state.csv, kept-on-today's-stack subset 1,672; Flatbase: 610, reports/FLATBASE_REDESIGN_2026-12-12_data).
  **FRESH evidence = fills opened after this file's commit** — the B30 fills (11-18 → 12-14) are shown but marked in-sample for ① / ⑤ / ⑥ (the
  give-back observation that motivated them came from B30).
- **Futures prices only** (aggTrades / 1m / 5m fapi or data.binance.vision futures), never spot. Exits walked on 1m with the backtest's 5m
  convention shown beside (DL 752 parity); an exit that reacts inside a bar is decided on 1m.
- **Filter zone = real fills traded in it + refusals** (DL 752 rule) — n/a here (no armed filter is being judged), stated for ②③.
- **Totals and one-size DCR** (X = invest × 0.24375 × lev of TODAY, every calendar day, UTC close day), max DD, worst day, LOO, day-block
  bootstrap (4,000, seed 14). Market-wide variables counted in DAY / window units.
- **Pass bar for an EXIT (①, ⑤):** on the backtest, per-fill Δ vs today's exit > 0 with the two-sided 95 % day-block CI above 0, better in
  ≥ 4 / 7 (DIST) or ≥ 4 / 6 (EXH) half-years, Σ Δ without the best 5 % of fills > 0, DCR and max DD not worse; AND on the real fills (batch +
  fresh) Δ ≥ 0. The EXIT/STOP rule (CLAUDE.md): read on the live-stopped cohort — split saved (live-stopped, exit earlier at a smaller loss)
  vs cut (winners the exit closes early); a fill the exit never touches must show Δ = 0.
- **Pass bar for an ENTRY FILTER (②③):** the CLAUDE.md expectancy bar on the BLOCKED cohort at 1× — WR < the sleeve's breakeven WR · avg < 0
  with 95 % day-block confidence · ≥ 8 distinct days, no day / pair ≥ 50 % of the loss · N ≥ 15 — plus same sign DESIGN / HOLDOUT and worse
  in ≥ 2 / 3 of the half-years with ≥ 10 zone fills. A worse-but-profitable zone = size information, never a filter.
- **Family:** the six studies are one family; the variants inside each are listed below and nothing else is tested. A pass on fewer than
  the stated cohorts = OBSERVE line candidate only (OBSERVE-FIRST rule), with the 30–50 % haircut and the operator's decision.

## 2 · The six studies

### ① DIST — thesis-invalidation exit
Theory: DIST shorts a distribution candle; if a later CLOSED 15m bar closes back above that candle's level, the sellers did not hold → the
thesis is wrong → exit at that close (market, taker + the 0.10 model slip) instead of waiting for Exit B's 1.5 × ATR / 6 % stop. Exit B's TP and
24 h stay. Signal candle = the 15m bar whose close fired the signal (its open O, low L, close C from futures 15m klines).
Variants (3): **R-OPEN** a 15m close > O · **R-MID** a 15m close > (O + C) / 2 · **R-OPEN-1H** R-OPEN only after the first hour (no exit in
the first 4 bars). Benchmark: Exit B.

### ② FLATBASE — thin book at entry
Theory: a thin offer side lets one order squeeze a short (JOE 12-13: one sweep, −12.7 %). Zone (block) = the real fill's ask-side book within
0.5 % (`entry_book_exit_usd_05`) **< $20,000**; sensitivity **< $50,000** (reported, not decisive). Backtest proxy (no book): 24 h quote
volume **< $30M** (`qvol24`); sensitivity < $50M. Coverage of the stamp stated; unscored fills are not "rest".

### ③ FLATBASE — price vs the spike VWAP at the 4 h confirm close
Theory: Flatbase shorts a pump that FAILED below its spike-anchored VWAP; if the 4 h confirm close is back near / above that VWAP the failure
is not holding. Zone (block) = confirm close ≥ VWAP × (1 − **1 %**) (i.e. within 1 % below or above); sensitivity ≥ VWAP × (1 − 2 %). Real fills:
the journal `fb_vs_vwap_pct` at the confirm decision (else rebuilt); backtest: VWAP rebuilt from the 5m paths (typical price × volume from
the spike bar, the engine's convention in services/flatbase.py) at the confirm close.

### ④ FLATBASE — in-trade order flow exit (Route B)
The DL 746 machinery and its three frozen trigger DEFINITIONS (T1 short-liquidation burst, T2 ask-side thinning, T3 taker-buy burst), each
in its two arming variants (6 rows), applied to FLATBASE fills with Route B coverage (≥ 80 % of minutes, the DL 746 coverage rule).
Thresholds re-derived outcome-blind on the Flatbase DESIGN minutes by the DL 746 rule (quantile of the pre-trigger pool), frozen in a § 8
addendum to THIS file before any trigger is joined to a price path. Benchmark: Flatbase's live exit (net TP +5 / price stop +10 / 72 h).
DESIGN = Flatbase Route B fills opened before 2026-12-14; HOLDOUT = after. DL 746 pass bar (fired ≥ 5, Σ Δ > 0 and without the best,
saved ≥ cut, family timing p ≤ 0.10) then HOLDOUT confirm. Expected power is LOW (≈ 20 covered fills now) — a 0-survivor result is the likely
outcome and is reported as such.

### ⑤ EXH — thesis-invalidation exit
Theory: EXH shorts a pump whose 15m RSI fell back below 70 (exhausted); a bar that re-asserts the pump says it was not exhausted. Exit at the
close of that 15m bar (taker + slip); today's TP 7 / stop / 24 h otherwise. Variants (3): **H-HIGH** a 15m close > the signal bar's high ·
**H-RSI** 15m RSI(14) closes back > 70 · **H-HIGH-1H** H-HIGH only after the first hour. Benchmark: today's EXH exit (TP min(20 × ATR, 7) /
SL min(1.5 × ATR, 6) / 24 h).

### ⑥ EXH — same-window stop clustering + size by edge
Theory: EXH's bad days are several shorts stopped together by one market bounce. Window = the UTC clock hour of the stop. Report: stops per
window (distribution), cost of the worst windows at today's size, share of the batch loss in windows with ≥ 3 stops. Rule tested (1 variant
+ 1 sensitivity): **at most 2 NEW EXH entries per rolling 60 min** (sensitivity: 3) — the later signals in the window are skipped (priced as
the rule would leave them). Judged ONLY on: DCR, max DD, worst day (real batch + backtest, window units) — it passes when max DD and worst
day improve AND DCR does not fall on the backtest, in ≥ 4 / 6 half-years. It is an entry-rate limit, NOT a per-sleeve slot cap (operator
rejected those, DL 542). Plus the SIZE-BY-EDGE read (CLAUDE.md, DL 547): Kelly at the one-sided 95 % Wilson WR floor of EXH's kept fills vs
today's 0.5 × 5× (per-stop cost ≈ 3.7 % of the account), with the same-window stop count — information for the operator, no pass bar.

## 3 · Blind spots (known now)
Book stamps exist only on fills since the depth guard (DL 551 / 584) — ② on real fills only, the backtest uses the volume proxy. Route B
covers ≈ 120 hot coins from 2026-11-19; ④ is underpowered. The 15m signal-candle levels for ① / ⑤ on real fills come from klines, not
stamps (the journal has the decision price only). Funding is priced on real fills (booked) and on backtest fills where the source has it.
