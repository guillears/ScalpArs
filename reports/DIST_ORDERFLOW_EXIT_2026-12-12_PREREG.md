# DIST order-flow EXIT — PRE-REGISTRATION (written 2026-12-12 ~20:00 UTC, BEFORE any trigger was joined to a price path)

Research only. No bot / config / test change. Script: `scripts/DIST_ORDERFLOW_EXIT_2026-12-12.py` (`--thresholds` → `--design` → `--holdout`).
Nothing in sections 1–7 is edited after the DESIGN run. The numeric thresholds are filled in **section 8** by the `--thresholds` step,
which reads Route B order-flow values only (no price path, no exit, no outcome), and are frozen before `--design` runs.

Disclosure: the booked outcomes of the 18 real kept fills (12 went our way first, 6 gave back from ≥ +4 %, 7 hit TP 10) were known from
earlier studies (TP45_RECHECK, EXH_DIST_WL_1212) before this file was written. The trigger definitions below come from the squeeze theory and
the house conventions (DL 626 windows, DL 647 arm level), not from those fills; the thresholds come from outcome-blind quantiles.

## 0. Prior-study check (CLAUDE.md, DL 623)

| study | what was tested | verdict | what is NEW here |
|---|---|---|---|
| DL 602 (11-20) | Route B first look, DIST N = 2 (KERNEL's stop came inside a short-liquidation burst) | queued: "exit on a short-liquidation burst" | this study IS that queued test |
| DL 626 (11-22) | 8 order-flow + 3 candle signals as an add-on exit armed at ½ TP; DIST REAL 3 fills, SHADOW 77 (2–3 days) | no change; every DIST signal that fired cut CYBER | — |
| DL 716 (12-10) | frozen DL 626 re-read, 21 days; DIST 15 kept: CAPITULATION_LIQ +1.31 = ½-TP +1.20 vs booked +0.58 | CLOSED: the gain is the earlier take-profit, not the flow | the benchmark lesson is built in: a trigger must beat RANDOM exit timing on the same armed fills (§ 6) |
| DL 637 (11-24) | TP touch × order flow ("don't sell, trail") | null | — |
| DL 603 / 645 / 647 / 728 / 732, B29 give-back grid | every PRICE exit (TP 3–8, trails, BE locks, quick TP) | all lose in the 3-yr backtest | an exit on FLOW, not on a price level |

Genuinely new: (a) **T1 = liquidations of OUR side** (shorts force-bought) — DL 626's CAPITULATION_LIQ used the OTHER side (longs force-sold,
a take-profit read); (b) **T2 = ask-side depth vs its own value at entry** — DL 626 had only the bid/ask imbalance (BOOK_FLIP); (c) a DIST-only
squeeze theory, armed at +2 % (not ½ TP); (d) the sample = every kept DIST signal 11-18 → 12-12 (backtest chain + real fills), not 3 fills;
(e) a timing null. T3 (aggressive taker buying) overlaps DL 626's AGAINST_BURST / TAKER_FADE in spirit — kept because the brief names it,
disclosed here as a partial repeat. DL 716's re-open clause ("only with a new theory naming a full-book variable"): T2 uses the top-20 book
(covers all hot coins, not only the ≤ 40 full-book coins); this study runs on the operator's / caller's explicit ask — disclosed.

## 1. Theory

A DIST short is a pumped coin sold on a high-volume red 15m candle. Two kinds of trade go our way first:
- **runner** — distribution continues: sellers keep hitting bids, the ask side stays stocked, price grinds to TP 10;
- **give-back** — a squeeze: shorts that piled in are forced to buy (short liquidations), sellers pull their offers (the ask side within 0.5 %
  of mid thins), aggressive buyers lift the offer (taker-buy share jumps); price then runs back through the entry to the stop.

If the squeeze shows in the flow BEFORE price reaches the stop, a market exit on the flow saves give-backs. It must not fire on runners
(which pause and bounce too). Predicted sign: Σ Δ > 0 with more give-backs saved than runners cut.

## 2. Sample and split

- **Signals** = every DIST signal kept on TODAY's stack, union of
  ① the DIST backtest's own L1 rows 11-18 → 12-11 13:21 (`reports/B29_DIST_PARITY_2026-12-11_data/new_rows.csv`, `kept == True`; parity with
  live proven, same exits 12/12) and ② the real DISTRIBUTION_SHORT fills kept on today's filters (`reports/TP45_RECHECK_2026-12-12_fills.csv`
  sleeve DIST `kept`, stamps from the newest orders export). Same pair within 15 min of a backtest row = ONE signal, the REAL fill wins
  (real price, real stamps). Real fills today's filters block are out.
- **DESIGN** = signals with entry ≤ 2026-12-12 23:59 UTC. **HOLDOUT** = later signals (real DIST fills from the orders exports, CLOSED,
  operator-closed out, + any later kept backtest-chain rows if the parity chain is extended), read ONCE at the first of: **≥ 30 HOLDOUT signals
  with Route B coverage** or **2027-01-15 00:00 UTC**. If DIST's entry filters change before the read, HOLDOUT rows are re-screened on the
  stack that was live at the DESIGN freeze (stated in the read).
- **Route B coverage** (per signal, per trigger): T1 needs every Route B hour from entry − 5 min to the Exit B exit loaded (the liquidation
  stream is all-market: no row = $0). T2 / T3 need the coin's book / trade rows in ≥ 80 % of the minutes from entry to the Exit B exit AND
  the pre-entry reference (≥ 3 book rows in [e0 − 5, e0) for T2; ≥ 30 rows in [e0 − 60, e0) for T3). Uncovered = out of that trigger's read,
  counted — never Δ = 0.

## 3. Price path and the benchmark (Exit B)

Futures 1m klines only (public fapi through the scouts' budgeted cache, `scout_dist_tp_shadow.fetch_bars`; never spot). Exit B walk =
`scout_dist_tp_shadow.walk_x` unchanged: from the minute AFTER the fill minute; stop first on a bar touching both, a gap books the open;
TP = maker limit, needs 0.05 % through, books the line; 24 h → the open of the first bar ≥ entry + 24 h. Levels: real fills = their stamps
(`services.distribution.row_levels`); backtest rows TP min(20 × ATR15, 10) / SL min(1.5 × ATR15, 6) from `atr15_pct`. Entry price: real =
`entry_price`; backtest = the open of the 1m bar starting at the 15m close (te = close + 15 s, so the walk starts one minute later, like a
real fill). Costs (the DIST scouts'): entry fee 0.05, taker exit 0.05 / maker TP 0.02, entry leg still owed (real: `entry_leg_slip`;
backtest: 0.10), taker exit slip max(model slip, 0.10). No funding (stated; ≤ 24 h, as the scouts).

## 4. Triggers (frozen definitions; m = a closed UTC minute of Route B data, e0 = the entry minute)

| # | name | fires at minute m when | why |
|---|---|---|---|
| T1 | SHORT_LIQ_BURST | short-liquidation $ on the coin summed over [m − 2, m] ≥ **L\*** | shorts are being forced to buy = the squeeze is firing |
| T2 | ASK_THIN | mean ask $ within 0.5 % of mid over [m − 2, m] ÷ median ask $ within 0.5 % over [e0 − 5, e0) − 1 ≤ **−X\*** | sellers withdraw from the offer |
| T3 | TAKER_BUY | taker-buy share Σbuy ÷ Σ(buy + sell) over [m − 4, m] ≥ **Y\***, with Σ(buy + sell) over [m − 4, m] ≥ the pre-entry 5-min mean (Σ over [e0 − 60, e0) ÷ 12) | aggressive buyers lift the offer, on real volume |

Each trigger in two arming variants (6 rows = the whole family; nothing else is tested):
- **A2 (primary)** — armed only once the trade has reached ≥ +2 % (the lowest 1m low of the bars from the walk start through minute m ≤
  entry × 0.98; +2 % = the DL 647 DIST_TRAIL_SHADOW arm, chosen before this study);
- **A0 (secondary)** — armed from the first in-trade minute (m ≥ e0 + 1 min).

Only minutes m ≥ e0 + 1 min count. **Exit action:** market close at the OPEN of the 1m bar starting at m + 2 min (the house latency of
`route_b_signals/common.py`: signal = end of minute m → act at the open of m + 2) if Exit B has not exited on an earlier bar; on that bar the
open is taken before any intrabar stop / TP. Costs: entry as § 3, taker exit 0.05 + max(model slip, 0.10). Sensitivity (shown, never
deciding): act at m + 1; exit slip = the recorded book cost to buy $10k at minute m when larger than 0.10.

## 5. Outcome-blind thresholds (rule frozen here; numbers in § 8)

Pooled over every DESIGN signal's minutes m ∈ [e0 + 1 min, e0 + 24 h) with the variable scored (fixed window, independent of any exit):
- **L\*** = the 95th percentile of the NON-ZERO 3-min short-liquidation sums (a burst among liquidation minutes);
- **X\*** = 1 − (the 1st percentile of the ratio mean ask $ [m − 2, m] ÷ pre-entry median ask $), i.e. T2 fires on the thinnest 1 % of minutes;
- **Y\*** = the 99th percentile of the 5-min taker-buy share among the minutes passing the volume floor.
Shown beside them (outcome-blind): the share of DESIGN signals on which each trigger fires at least once in the 24 h window.

## 6. Comparison, statistics and the pass bar

Per covered signal: Δ = net(trigger variant) − net(Exit B), % of notional, 1×. Δ = 0 when the trigger does not fire before Exit B exits.
**saved** = Δ > 0 (count, Σ) · **cut** = Δ < 0 (count, Σ), split by the Exit B outcome (stop / TP / time).
**Timing null (luck):** keep the set of signals on which the variant fired; for each, replace the trigger minute by a minute drawn uniformly
from that signal's eligible minutes (armed per the variant, scored, and early enough that the exit bar comes before Exit B's exit); 4,000
draws, seed 12. Per row p = P(null Σ Δ ≥ observed Σ Δ); family-wise p = single-step max-T over the 6 rows (each row's draws standardised by
its null mean / sd; draws independent across rows = conservative).
**DESIGN pass (a row is a SURVIVOR only if ALL hold):** fired ≥ 5 · Σ Δ > 0 · Σ Δ without the single best Δ > 0 · saved count ≥ cut
count · family-wise timing p ≤ 0.10. Survivors are frozen in `reports/DIST_ORDERFLOW_EXIT_2026-12-12_SURVIVORS.json` (never edited).
**HOLDOUT confirm (each survivor, same frozen thresholds):** Σ Δ > 0 ∧ without the best Δ > 0 ∧ saved ≥ cut on the HOLDOUT signals.
Only a confirmed survivor may be PROPOSED — and then as an OBSERVE line first (OBSERVE-FIRST rule), with the locked gates, the 30–50 %
haircut, the live costs and the operator's OK. A failed or 0-survivor DESIGN = no change, no line.

## 7. Blind spots (known before the run)

- N is small (≈ 20 DESIGN signals; ≈ 6 give-backs) — a pass is a lead, not evidence; HOLDOUT decides.
- The liquidation stream is a SAMPLE (Binance forceOrder snapshots: ≤ 1 print / symbol / second).
- Route B book is the top 20 levels, minute means; sub-minute order of flow vs price is unknown; the full book (≤ 40 coins) is not used.
- 1m bars: a stop and the trigger exit in the same minute are ordered conservatively (trigger acts only at a bar OPEN).
- Backtest rows enter at the 1m open after the 15m close (real fills land 10–26 s in); funding not charged.
- Coins off the recorder's hot list during the trade are uncovered (coverage reported); coverage may correlate with the outcome.
- No same-minute "would the bot have seen it" check of the recorder's publish lag (Route B is research data, not a live feed).

## 8. FROZEN THRESHOLDS (filled by `--thresholds`; outcome-blind)

Frozen 2026-12-12 19:59:02 UTC by `--thresholds` (Route B values only; no price path read). DESIGN signals 22 (real 18, backtest kept 16 of which 12 = a real fill). Route B hours 379 / 412 loaded.

| trigger | rule | frozen value | pool (minutes) | DESIGN signals scored · firing at least once in 24 h |
|---|---|---|---|---|
| T1 | 3-min short-liq $ ≥ L* (q95 of non-zero sums) | **L\* = $15,473** | 9,715 non-zero of 27,487 | 21 · 16 |
| T2 | ask $ ±0.5 % (3-min mean) ÷ pre-entry median ≤ q01 | **ratio ≤ 0.359 (X\* = 64.1 % thinner)** | 26,158 | 19 · 2 |
| T3 | 5-min taker-buy share ≥ Y* (q99, volume floor) | **Y\* = 0.611** | 3,338 | 17 · 4 |
