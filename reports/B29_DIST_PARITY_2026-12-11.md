# B29 DISTRIBUTION_SHORT parity — market or live-vs-backtest gap? (2026-12-11, research only, no bot / config change)

**Question (operator 12-11, "extend the DIST backtest too"):** the 17 real DIST kept fills of 11-18 → 12-11 made 35 % · −0.02 %/fill, all in the
BTC crash market (BTC 20–37 % under its 30-day high), where the backtest's crash-zone kept fills had made +0.94 %/fill. Would the backtest
also have lost on those days (the market), or did live trade worse than the backtest (a gap: entry timing / price, Exit B, funding, execution)?
CLAUDE.md GO-LIVE PROTOCOL ③.

**Method.** The backtest chain that produced `DIST_WL_2026-11-18_trades.csv.gz` re-run UNCHANGED (modules imported, not copied):
`exh_expand_realis.spikes_one` (every bar-rule spike, 72 h windows) → `unified_short_build._work` (VSW15 · vol24 ≥ $20 M · ATR15 · rsi1h ·
metrics top_pos_chg4h · funding at entry · LIVE exit = TP min(20×ATR15, 10 %) maker / stop min(1.5×ATR15, 6 %) / 24 h, real funding) →
L1 (g_VSW15 ∧ top_pos_chg4h ≤ −0.01097), one position per pair, `unified_short_lib.net` (slip 0.10 / side taker, fees 0.05 + 0.05 | 0.02) →
today's stack (rsi1h ≥ 74.07, DL 651 crash-funding block). Config check: `trading_config.json` Exit B = TP 20×ATR cap 10 %, SL 1.5×ATR cap 6 %,
24 h — identical. The only change: data sources appended — 5m klines 11-01 → 12-11 15:40 UTC (HT_UNIVERSE 12-09 data.binance.vision cache,
the B29_FB_PARITY fapi tail read-only, an own fapi tail: 329 calls, weight header read), data.binance.vision daily metrics for the 94 pairs with
a VSW15 bar ≥ 11-17 (6 pair-days of 12-11 not yet archived → fapi top-position ratio), fapi fundingRate for those 94 pairs.
Script `scripts/B29_DIST_PARITY_2026-12-11.py` (stages data · spikes · rows · meta · rows2 · run); rows in `reports/B29_DIST_PARITY_2026-12-11_data/`
(`selected_rows.csv` = every one-position L1 fill 2023-07 → 12-11 with the kept flag; `new_rows.csv`, `parity_*.csv`, `regime_table.csv`).

## ① Validation — the extended run reproduces the backtest

| check | result |
|---|---|
| spikes before 11-15 (old allspk_meta vs rebuilt) | 9,936 vs 9,936 — identical; +354 new spikes after 11-15 |
| kept fills entry < 11-18 (reference 1,493) | **1,493 / 1,493 matched (pair, entry), net identical within 0.01 % on 1,493 / 1,493 (100 %)** |
| rebuilt-only | 24 (all 2023-07 → 2024-05, all now with a readable top_pos_chg4h: metrics caches other studies added after 11-18) — not a logic change; avg +0.96 vs +0.98 with / without them |

The universe follows today's blacklist (config) and excludes TradFi perps (as the FB parity run).

## ② Same-day parity, 11-18 → 12-11 13:21 (the export)

Every one of the 21 real DIST fills has a backtest L1 row at the same 15m close (no real-only fill: universe, VSW15, top_pos and RSI all agree;
rsi1h and top_pos_chg4h equal the live stamps to 2–3 decimals).

| set | N | real WR · avg %/fill | backtest same fills WR · avg |
|---|---|---|---|
| **both kept (matched)** | 12 | 25 % · **−1.62** | 25 % · **−1.74** |
| real kept · backtest crash-blocks (DL 651 variable differs, below) | 5 | 60 % · +3.82 | 60 % · +3.67 |
| real blocked by DL 651 (flagged) · backtest blocks too | 4 | 0 % · −5.65 | 25 % · −1.91 (one fill exits differently, below) |
| backtest-only kept (no live fill, live never held the pair ± 24 h) | 4 | — | 75 % · +5.58 |
| **real kept total** | 17 | 35 % · **−0.02** | — |
| **backtest kept total (today's stack)** | 16 | — | 38 % · **+0.09** |

Before the stack: all L1 one-position backtest fills 113 · 36 % · +0.24 (RSI blocks 81, crash block 16).

**Matched both-kept fills (12) — gap decomposition** (real − backtest, % of notional per fill):

| component | mean |
|---|---|
| total gap | **+0.12** (real slightly better) |
| entry (real fill vs bar open, net of the backtest's 0.10 slip) | −0.87 |
| exit (incl. the backtest's 0.10 taker exit slip) | +0.99 |
| fees (paper 0.06–0.09 vs backtest 0.07–0.10) | +0.01 |
| funding | −0.00 |

Exit reason same 12 / 12 (3 TP, 9 stops); net flips backtest TP → live stop **0**, reverse 0. Entry: median 12 s after the 15m close, fill
median −0.53 % below the bar open (decision price vs open −0.02 %: the drop happens in the seconds after the close + the paper entry slip
model); because Exit B's TP and stop are anchored to the real entry, the whole bracket shifts with it and the exit leg gives it back, so the
entry delay costs nothing net on these fills. Across all 21, one exit disagreement: a DL 651-blocked fill entered 5.5 % below the decision price,
its stop (entry + 6 %) sat just above the close and was hit, while the backtest's bracket from the open reached TP — blocked on both sides, so it
does not touch the kept result, but it is the one case where entry drift changed the outcome.

**DL 651 variable mismatch (parity finding, no change proposed):** live blocks on the coin's funding at the decision (premiumIndex, stamped
`entry_funding_rate`); the backtest that sized DL 651 uses the last SETTLED rate (`fund_last`). They agree on 16 / 21 fills; on 5 the last
settlement was ≥ +0.005 % while the live rate had already turned negative — live kept them (+3.82 %/fill here). Same BTC-drawdown side.

**Backtest-only (4):** no live fill and no live DIST position on the pair within 24 h; the export carries no refusal rows, so the reason
(live spike detection / episode, live data at T, book) cannot be named from data.

## ③ Plain answer

**The market, not a gap.** On the identical 12 fills live and the backtest booked the same exits (12 / 12) and live was +0.12 %/fill
*better* (−1.62 vs −1.74). The backtest on the same days, today's stack, made **+0.09 %/fill (16 fills, 38 %)** vs real **−0.02 (17, 35 %)**;
the −0.11 difference is set membership, not execution — 5 fills live kept through the funding-variable difference (+3.82) vs 4 backtest-only
fills (+5.58), N = 4–5 each, noise. The backtest's crash zone simply did not repeat its history on these days (15 bear-crash fills −0.55).

## ④ Backtest by BTC regime, kept fills 2023-07 → 12-11 (day units, 90 % day bootstrap of the mean %/fill)

| BTC daily (EMA50 vs EMA200, prior day) | BTC vs 30 d high | N | days | WR | avg | 90 % CI | of which before 11-18: N · avg · 90 % CI | 11-18 → 12-11: N · avg |
|---|---|---|---|---|---|---|---|---|
| bear | > −20 % | 448 | 194 | 46 % | +1.39 | +0.82 … +1.96 | 448 · +1.39 · +0.82 … +1.96 | 0 |
| bear | **≤ −20 %** | 53 | 35 | 40 % | **+0.17** | **−1.60 … +1.89** | 38 · +0.45 · −1.77 … +2.51 | 15 · −0.55 |
| bull | > −20 % | 1,024 | 485 | 41 % | +0.77 | +0.41 … +1.12 | 1,024 · +0.77 · +0.41 … +1.12 | 0 |
| bull | ≤ −20 % | 8 | 6 | 63 % | +4.37 | +1.20 … +9.52 | 7 · +3.61 · +0.26 … +9.45 | 1 · +9.66 |

Meaning: the "+0.94 %/fill in the crash zone" was 45 fills on ~40 days, almost all bear-crash at +0.45 with a CI spanning −1.8 … +2.5 — never a
proven edge. With the new days the bear × crash cell is +0.17 (CI −1.60 … +1.89): DIST's edge lives outside the crash zone (both trends, CI
above 0); inside it the backtest is flat. This is a market read for the next review, not a filter proposal (single cell, 35 days, would face the
locked expectancy bar and the window-units rule).

## What this could not do
- Name why live missed the 4 backtest-only fills (no live refusal log in the export).
- Price exit slippage from ticks (paper stops are booked at the stop; the decomposition uses the booked prices).
- 12-11 metrics came from the fapi ratio (archive not yet published) — affects only rows after the export cut.
- Paper only: live costs (real book walk on these thin coins) are not in either side.
