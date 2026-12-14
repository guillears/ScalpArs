# WILLY_HT backtest re-audit: the three open items of DL 701 / 713 (2026-12-14, research only)

The operator asked: "really re-audit the backtest, make sure ALL filters are correctly applied, including the recent crash filter."
No bot, config or service change was made.

Scripts:
- `scripts/HT_BACKTEST_REAUDIT_2026-12-14_fetch.py`: 5m klines 12-09 → 12-14 from vision plus fapi. Peak used weight was 176 per minute.
- `scripts/HT_BACKTEST_REAUDIT_2026-12-14_gen.py`: an independent signal generator built on the engine's own functions ("G").
- `scripts/HT_BACKTEST_REAUDIT_2026-12-14.py`: the three items.

Data and full printout: `reports/HT_BACKTEST_REAUDIT_2026-12-14_data/`. It holds `run_output.txt`, `real_fills.csv`, `item1_window_fills.csv`, `item2_matched.csv`, `g_kept_ext.csv`, `rebuild_kept_window.csv` and `g_signals.pkl` / `g_priced.pkl`.

## What DL 701 / 713 already settled (not redone)
The gate-by-gate audit found every live gate applied: FAILED_SPIKE, NEAR_HIGH ≥ 0.7, BURST, entry A / red bar / cold window / no-miss / turnover, one position per coin, today's exit, and MARKET_CRASH. On today's stack: **335 · 39 % · −0.12 %/fill**. The live coin list does not change that. The live-window gap was read as the market plus a lucky window.

Three items were left open:
- **Recall:** 13 of 49 real fills have no backtest twin, and they averaged +2.18.
- **Price gaps:** the 36 matched fills show real −0.39 vs backtest +0.45.
- **New fills and config drift** since 12-09.

## Method
- **Real fills.** Every FRENZY_WILLY_HT fill in `exports_archive`, deduplicated on opened_at · pair · direction: 82 fills, 10-23 → 12-14. Each is re-priced at today's exit (+6 net maker / −4 / 24 h, 1m path, 0.10 stop slip, fees, real funding) from its **booked** entry price and minute.
- **Today's filters on the real stamps.** These are the BATCH28 rules (FS, NEAR_HIGH, BURST, price cap) plus the crash state at entry.
- **Backtest (A).** The 1,142 rebuild signals, priced at today's exit with E = 1m open × 1.001. The audit's step ③ was reproduced exactly: 335 · −0.12.
- **Why a new generator was needed.** The rebuild's code and `sig_all.pkl` are no longer on disk, and its data ends 11-17. So I rebuilt the entry side from the engine's own functions as G:
  - `frenzy_walk` on 1,499 closed 5m bars, using the rebuild's staggered normal-hour model.
  - `frenzy_flagged`: a verified episode, ≤ 96 h old. WILLY is judged only on flagged pairs.
  - `frenzy_willy_new_flag` with the seen-spike memory.
  - The cold window (3 bars) and R_NOMISS.
  - The first red bar (close < open) within 60 min.
  - The SPLIT read list (HT_UNIVERSE rule, extended past 12-08 with the same code).
- **G's gates.** FS, NEAR_HIGH, BURST, price cap, funding guard, one position per coin and crash use the same code as the audit.
- **Crash state.** The 12-09 file, extended hourly with `services.market_crash.state`. It agrees with the file on 353 of 353 overlap hours.
- **Turnover route.** Taken from the live journal's R at that red bar where one exists (145 decisions). Otherwise it is estimated from mcap stamps (209). If there is no cap anywhere (70), the setup is not HT; live refuses an unreadable turnover.
- **Size.** DCR is at one size: X = 0.75 × 0.24375 × 8 = 1.4625.

### Is G faithful?
These checks cover the overlap with the rebuild, 10-23 → 11-17.
- G finds **102 of 102** rebuild HT signals. Of G's HT-routed decisions, 98 % are in the rebuild.
- On the 102 shared signals G and the rebuild agree **100 % on FAILED_SPIKE, NEAR_HIGH and BURST, and on net within 0.05 pt**.
- On the real fills G twins, its dip matches the bot's stamp: correlation 0.98, the same side of 0.7 on 23 of 23. vs-VWAP falls on the same side on 61 of 62. Pre-vol / cloc correlation is 1.00 / 0.996.
- **Caveat:** the turnover estimate misroutes a few signals. Over the same weeks G keeps 26 against the rebuild's 30. All 30 are in G; 4 get an estimated R < 1.

## Item 1: the recall gap

### Real fills 10-23 → 11-17 (49) vs the rebuild (pair ± 15 min): 36 matched, 13 unmatched (+2.18)
| why the backtest has no twin (from the live journal + the 11-19 parity file) | N | avg at today's exit | kept by today's filters | kept avg | G finds it |
|---|---|---|---|---|---|
| A · same setup, live entry **delayed** at the first red bar by WILLY's old slot cap / turnover cap unread (twin at that earlier red bar books −4.0 to −4.1 avg) | 5 | +2.05 | 1 | +6.00 | 0 |
| B · **late re-arm**: the episode's spike re-anchored ≥ 1 bar later → a "new flag" A 6–40 h after the spike | 5 | +4.06 | 1 | +6.00 | 0 |
| C · rebuild normal-hour model sees no episode on that bar | 2 | −4.12 | 0 | — | 0 |
| D · different episode anchor (live joined late, anchored a newer spike) | 1 | +6.00 | 1 | +6.00 | 0 |

- **On today's filters only 3 of the 13 survive** (all +6). Today's filters keep 13 of the 49 fills: 10 matched (real +4.13 vs backtest +4.14) and 3 unmatched. So the recall of **kept** fills is 77 %. The other 10 unmatched fills are FAILED_SPIKE-blocked on both sides.
- **G misses exactly the same 13.** None of them can be produced from klines. They come from live state:
  - slot or cap delays, both old config: WILLY's slot cap was raised to 10 on DL 542, and the cap wait came with DL 629;
  - the moment a long episode re-anchors, which depends on the norm-refresh phase, i.e. when the process started.
- **Late re-arms are in the backtest too.** They make up 22 % of the rebuild's HT entries, 15 % of G's and 16 % of real fills. They fall on different bars, not in a different amount.
- How late re-arms perform on today's filters:

| cohort | late re-arms | on-time |
|---|---|---|
| real | 6 · 100 % · +5.99 | 29 · 69 % · +2.92 |
| G (same weeks) | 11 · 45 % · +0.60 | 44 · 61 % · +2.14 |

  The real late re-arms were the lucky ones.

### Reverse: backtest-kept signals the live bot did not take
| window | taken | not taken |
|---|---|---|
| 10-23 → 11-17 (rebuild, DL 701) | 11 · 73 % · +3.39 | 19 · 32 % · −0.85 |
| 11-17 → 12-14 (G, new) | 16 · 56 % · +1.58 | 12 · 75 % · **+3.51** |
| both | 27 · 63 % · +2.32 | 31 · 48 % · +0.84 |

Why the 12 newer ones were not taken (live journal):
- 4 are NEAR_HIGH refusals under the **old 1.4 % cut**, which changed to 0.7 on 12-01. At 0.7, 3 would have been taken; one (ME) is a value difference, with the live dip 0.52 vs G 0.88.
- 1 is a BURST refusal on the boundary (cloc 0.50 vs 0.50).
- 2 are live dislocation refusals (execution).
- 4 are G late re-arms that live re-armed at another time or not at all.
- 1 was blocked because live already held the coin.

The sign of the "not taken" set flipped between the two windows (−0.85 → +3.51). That is not what a mis-coded rule in the backtest would produce, which would show up the same way in both windows. **Verdict: the gap is random and comes from execution or old config. It is not a bias.**

## Item 2: price gaps on matched fills
| twins | N | booked | real at today's exit | backtest | within 0.5 pt (same exit) | same outcome |
|---|---|---|---|---|---|---|
| rebuild (≤ 11-17) | 36 | −0.33 | −0.39 | +0.45 | 92 % | 92 % |
| — kept by today's filters | 10 | +1.85 | +4.13 | +4.14 | | |
| G (11-17 → 12-14) | 26 | −0.02 | −0.22 | −0.57 | 92 % | 96 % |
| — kept by today's filters | 15 | +2.94 | +2.63 | +1.96 | | |

- **Exit era.** 21 of the 36 rebuild twins were booked on older WILLY exits. On the same exit their gap disappears (+2.25 vs +2.25).
- **The whole −0.84 rebuild gap is 3 outcome flips.** In each, the backtest hit TP and real hit the stop, at the same minute, with the real fill **0.42–0.64 % above** the backtest's assumed entry (open × 1.001). That is entry slippage, worse live, which pushes the −4 stop closer.
- **G twins.** There is 1 flip (RIVER 12-11). Real hit TP from a fill 1.66 % *below* G's minute-open entry, and G hit the stop. Here live was luckier.
- Everything else is within 1 pt. The median entry difference is +0.14 % (rebuild) and −0.01 % (G); the 90th percentile of |Δ| is about 0.75 %.
- Funding, stop-vs-TP ordering inside a bar, and exit time contribute nothing measurable: both sides use the same 1m walker.

## Item 3: new fills and config drift
- **Since 11-17 (33 fills):** 26 have a G twin (79 %), with the same outcome on 96 %. Real re-priced −0.22 vs G −0.57.
  - The 7 without a twin: 4 are late re-arms (EVAA ×3, RIVER 12-12, all +6); 2 are on-time fills that G reads at another bar (YB −4.1, WOO +6); EVAA 12-02 is −4.1.
- **Since 12-09 (6 fills):**
  - SKYAI, INIT and ICNT have twins with the same outcome.
  - RIVER 12-11 is a twin with a flipped outcome: real TP, G stop.
  - WOO 12-10 has G's decision on a different bar, within 2 h.
  - RIVER 12-12 is a late re-arm 25 h after its spike. It is the +1-bar re-anchor of the 12-11 episode (spike 13:35 → 13:40). G re-armed it at 11:15 instead.
- **Extended backtest, 11-17 → 12-14, on today's stack:** G 28 · 64 % · +2.41 (DCR +3.40 %/day) vs real kept 22 · 68 % · +2.78 (+3.09 %/day). The backtest agrees with live in these weeks.
- **Config drift since the 12-09 audit (`a1ca0bde`):**
  - HT keys changed: only `frenzy_willy_ht_lev_mult` (none → 0.4, i.e. 8×) and `frenzy_willy_ht_invest_mult` (none → 0.75). These are size only; the stop is price-based, so % per fill is unchanged.
  - No change to `frenzy_willy_*` entry / filter keys, `market_crash_*`, `frenzy_max_entry_dislocation_pct` (0.95) or `funding_guard_*`.
  - In code, `services/` changed HT only for sizing (DL 717 / 718).
  - Since the 11-17 backtest end, NEAR_HIGH moved 1.4 → 0.7 (12-01) and the price cap 1.0 → 0.95. The audit already applies both.
- **One gate missing from the 12-09 gate table:** the FUNDING GUARD (DL 566). It applies to HT, since FRENZY longs lost their exemption in DL 663. Proxy: the next settled rate ≥ +0.05 % within 15 min. It blocks 2 of the 335 (both −4.18), giving **333 · 39 % · −0.10**. Negligible.

## Verdict
**No finding changes the 2-year read.** The backtest is not biased:
- Every unmatched real fill traces to live state that no kline backtest can reproduce (old slot / cap config, re-anchor timing) or to entry slippage.
- An independent engine-function rebuild reproduces the backtest signal for signal.
- The "not taken" set swings sign between windows.

Corrected number (with the funding guard): **333 · 39 % · −0.10 %/fill**.

| | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 (to 11-17) | 2 years |
|---|---|---|---|---|---|
| avg %/fill | −0.81 | +0.75 | −0.79 | +0.09 | −0.10 |
| DCR %/day at X = 1.4625 | −0.47 | +0.32 | −0.64 | −0.12 | −0.21 (max DD −86 %) |

Halves' DCR is over each half's own span.

Adding the G extension to 12-14 gives 363 · 41 % · +0.07 (DCR −0.09 %/day), and lifts 2026-H2 to +0.49. The improvement is real but recent: one good month.

## What it means for HT's go-live case
- The backtest is a fair, unbiased reading. It even agrees with live in the last four weeks (+2.4 vs +2.8).
- So the real +3.5 %/fill is HT in a good stretch. It is not a hidden edge the backtest fails to see.
- Over two years HT is flat to negative and swings by regime. At 8× and one size its max drawdown is about −86 %.
- Live executes slightly worse than the backtest's assumed fill: 3 of 36 matched fills flipped to stops because the entry was 0.4–0.6 % higher. That argues for keeping HT's backtest as the planning number, not the live mean.
- The go-live order stays as it is (HT behind EXHAUSTION).
- Re-open trigger: if the G-extended backtest stays positive through the next 2026-H2 batch reviews, rerun this generator. It now extends with `..._fetch.py` + `..._gen.py`.
