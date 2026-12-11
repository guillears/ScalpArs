# WILLY backtest rebuilt on today's live stack (2026-12-10)

Research only. No bot code, config or test changed (DECISION_LOG 720). Re-run after the deep review (12-10): the G1 read is now limited to list passes at or before the entry (no look-ahead), the pre-live row counts days only to 10-07, and HT is priced at 8× in the joint book (DL 717).
Operator ask: "Rebuild the WILLY backtest with current filters." WILLY here means plain FRENZY_WILLY, not FRENZY_WILLY_HT.

**Files**
- Script: `scripts/WILLY_BACKTEST_TODAY_2026-12-10.py` (≈ 6 s, no network).
- Per-fill trades with every gate flag: `reports/WILLY_BACKTEST_TODAY_2026-12-10_trades.csv`.
- Real-fill parity: `reports/WILLY_BACKTEST_TODAY_2026-12-10_parity.csv`.
- Full printout: `reports/WILLY_BACKTEST_TODAY_2026-12-10_output.txt`.

## Plain answer

- **The −27.7 % worst day and the ≈ 3.6× cap do not stand on today's rules.**
  - The worst day was 2025-10-10, when the backtest made 19 buys on the crash bounce between 21:50 and 22:20 UTC.
  - The live bot would not have read 16 of those 19 coins. On that pass, 181 non-Alpha coins qualified for 25 places on the FRENZY read list. The bounce coins ranked 49th to 163rd.
  - With the read list applied, 2025-10-10 keeps 4 fills: −5.2 % of the account, not −27.7 %.
- **⚠ New: WILLY + HT together in the book of 4, with HT at 8× (DL 717), have a worst day of −18.0 %** (2026-02-08 and 2026-11-08; 3 fills each). That is close to the −20 % budget, so the two sleeves together cap near 5.5× for WILLY, not 8.9×.
- **The new worst day for WILLY alone is −11.2 %** (2025-01-13, 3 stops: LSK, ONG, ONT, the first 3 fills of the backtest; G1 history starts 2024-12-20, so this is not a warm-up effect). That is the same with or without the 4-position book.
  - Under the −20 % worst-day budget, WILLY's worst-day cap alone rises from K 0.72 (3.6×) to **K 1.78 (8.9×)**, the same as HT.
- **The edge verdict does not change.**
  - Today's stack: **514 fills · 61 % · −0.01 %/fill (−0.17 without the best 3) · PF 1.00 · −0.052 %/day · max drawdown −75 %**.
  - Kelly is 0 over the whole history and 0 in 3 of 4 half-years. Only 2026-H2 is positive (avg +1.02 %/fill, Kelly 7.75), and that comes from the live window the DL 527 filters were fitted on.
  - Before WILLY went live (to 10-07): 474 · −0.25 %/fill.
- **So the binding limit moves from "worst day" back to "edge".** The backtest finds none. The real kept fills (+2.75, in-sample) are the only evidence of an edge.

## 1. Earlier work on this backtest

| Earlier work | What it found | Era | What is new here |
|---|---|---|---|
| WILLY_BACKTEST_AUDIT_2026-11-18 | Rebuild gate audit. One missing guard, the G1 shortlist cap (non-Alpha 25 + Alpha 25), cut 66 fills (545 → 479; −0.08 → −0.05). | 11-18 stack | G1 rebuilt on the read-list machinery that was checked against live on 12-09 (HT_UNIVERSE). It cuts 24, not 66 (§ 6). |
| WILLY_BACKTEST_WHY_2026-11-18 | Exit replica faithful (119/121 same exit reason); entry stamps match. The filters separate nothing outside the live window. "Corrected" history 477 · −0.04. 2025-10-10: 20 fills, −46.6 pts; G1 would block 18 of 22. | V2b + runner | The day is now replayed through today's full stack and the book, and the effect on sizing is quantified. |
| SLEEVE_BASELINES_2026-11-18 | WILLY baseline: 0.8 fills/day · 60 % · −0.04. | 11-18 | Superseded by today's stack below. |
| BASELINE_TRADES_WILLY_HT_2026-11-18.csv | The 545-fill WILLY file. It was built by the independent rebuild (`wsim.run_portfolio`); that code and `sig_all.pkl` are **no longer on disk**. | V2b + runner | Used as the base. Today's gates are added row by row. |
| HT_BACKTEST_AUDIT / HT_UNIVERSE 2026-12-09 (DL 701) | HT audit. The live read list matches the rebuild (FOLLOW 100 %, UNFOLLOW 98 %, ticker gap 0.18 pt). | today | Its `qualifiers.pkl` and ranking code are reused for WILLY's G1. |
| SIZING_THREE_LIMITS_2026-12-10 (DL 716) | WILLY 538 fills (file + MARKET_CRASH). Worst day −42.6 % uncapped / −27.7 % through the 4-position book, so cap 3.6×. | file + crash | Reproduced exactly (538; −42.6 / −27.7; 530 vs 531 fills through the book is a tie-ordering difference), then re-read on today's stack. |

The re-open trigger fired: the 12-09 HT audit produced a live-validated read-list rebuild that the 11-18 WILLY file never had.

## 2. Today's live WILLY rules, gate by gate

Sources: `services/trading_engine.py` `_frenzy_open` and the WILLY eval, `services/frenzy.py`, `config.py`, `trading_config.json`.

**Signal and setup gates**

| Gate | Live value | In the 11-18 file? | Applied in this rebuild? | Fills removed from the 545 (alone) |
|---|---|---|---|---|
| FRENZY read list (G1): max(\|24 h chg\|, range) ≥ 15 % ∧ 24 h vol ≥ $20M ∧ COIN ∧ listed ≥ 90 d ∧ not blacklisted; \|chg\| qualifiers first, then the biggest move; cap 25 non-Alpha + 25 Alpha; flagged coins read for ≤ 96 h | `frenzy_shortlist_change_pct` 15 · `frenzy_min_volume_usd` 20M · cap 25 + 25 (DL 464) | **No**: every vision pair was read | **Yes**, from `qualifiers.pkl`. CARRY is the main variant (on the list in the cold window, or flagged from an earlier read spike ≤ 96 h). STRICT, LENIENT and ONE cap 50 are sensitivities. | **24** (25 % WR · −1.29 avg · Σ −30.9); STRICT 29, LENIENT 18, ONE-50 18 |
| Spike: 5m return ≥ 5 %, volume ≥ 20× normal, hour ≥ $2M, flag ≤ 96 h | 5 · 20 · 2M · 96 | yes (H8, 11-18) | yes, unchanged since 11-18 | — |
| Entry A on a new flag only (entry B off) · cold window 3 bars · red-bar wait ≤ 60 min | A on, B off · 3 · 60 | yes | yes | — |
| R_NOMISS late join + 24 h volume floor | on · $20M | yes (13 rows) | yes | — |
| Turnover R = 24 h vol ÷ market cap < 1 → plain WILLY (R ≥ 1 → HT); an unreadable R stays armed | `frenzy_willy_max_vol_mcap_ratio` 1.0 | yes (R max 0.995) | yes | — |
| Turnover cap fallbacks: DL 629 read waits ≤ 4 s; DL 646 Binance Alpha cap fallback | live | No (supply-table snapshot) | **Not rebuildable**: setups with no cap are not in the file (blind spot) | — |
| WILLY_GAP: ADX > 55 or EMA8−13 gap ≤ 0.90 % → block (DL 527) | armed | yes (ADX max 55.0, gap min 0.906) | yes | — |
| FAILED_SPIKE: signal close ≤ spike VWAP → block (DL 527) | armed | yes (vs_vwap min +0.006) | yes | — |
| Dislocation cap | 0.95 %, one-sided (DL 660 / 667) | 1.0 % proxy (open vs close) | yes on the proxy (0.95–1.0 band). Favourable moves > 1 % that the rebuild ended are not recoverable. | 0 |
| Funding guard: long skipped if the next funding ≤ 15 min away is ≥ +0.05 % (FRENZY longs not exempt, DL 663) | on · 0.05 · 15 | **No** | **Yes**; proxy = the next settled rate from the episode funding arrays (1 row unreadable) | **2** (avg −0.36) |
| Depth guard, both sides (impact 0.15 %, shrink to 0.25, $200 floor) | on | No | **Not rebuildable** (no order-book history) | — |
| MARKET_CRASH (DL 693): BTC −5 % vs its 24 h high ∧ < 1h EMA50 ∧ daily EMA50 < EMA200 ∧ (vol ≥ 2× ∨ ETH −5 %) | on | **No** | **Yes** (B28 crash state, closed-hour read, as in the sizing study) | **7** (43 % · −1.56) |
| Plain entries switch · global hold · bearish-day block · pair-day cap · market-volume gate | on (DL 595) · off · WILLY exempt · none · none | yes | yes (n/a) | — |

**Book and exit**

| Gate | Live value | In the 11-18 file? | Applied in this rebuild? | Fills removed from the 545 (alone) |
|---|---|---|---|---|
| WILLY slots · pair held within WILLY | 10 (DL 542) · any open position on the coin | yes (WILLY only) | yes; also across WILLY + HT in the joint-book variant (EXH / DIST / FLATBASE not modelled) | 0 |
| Shared book | `max_open_positions` 4 (redeploy on, hard 10) | **No** | **Yes**: ≤ 4 open, a fill opened while 4 are open is skipped; sleeve alone and WILLY + HT (HT at 8×) | file: 8 (531/530) · today: 0 |
| Size | 0.75 invest × 0.24375 ticket × 5× → notional 0.914 of the account | n/a | one size for every fill | — |
| Exit: V2b target max(+1.25, min(+8, net at spike high × 0.99)), resting maker · late TP +0.25 from 30 min · runner on coins with 1h EMA20 < EMA200 (2 × ATR trail, +0.10 floor) · stop −4 · 90-min cap | unchanged since DL 541 / 11-13 | yes (runner rows 145 = g1h < 0 rows 145) | yes (the file's prices; 1m paths, 0.10 % slip, fees, real funding) | — |

**Sequential stack** (crash → G1 CARRY → funding → dislocation): 545 → 538 → 516 → 514 → **514**.

## 3. Today's stack — results

The size is the same for every fill: notional 0.914 of the account. Days are counted by close date. DCR runs over every calendar day from 2025-01-13 to 2026-11-17. K = a multiple of today's size (K 1 = 5×).

| Set | N | WR | Avg % | w/o best 3 | PF | DCR %/day | Max DD | Worst day | Kelly K | 25-H1 | 25-H2 | 26-H1 | 26-H2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11-18 file | 545 | 60 % | −0.08 | −0.24 | 0.94 | −0.129 | −85 % | −42.6 % | 0 | 92 · −0.08 | 175 · −0.69 | 159 · −0.23 | 119 · +1.02 |
| + MARKET_CRASH (the sizing study's 538) | 538 | 60 % | −0.06 | −0.22 | 0.95 | −0.114 | −84 % | −42.6 % | 0 | 92 · −0.08 | 174 · −0.71 | 153 · −0.16 | 119 · +1.02 |
| + G1 read list (CARRY) | 516 | 61 % | −0.01 | −0.17 | 0.99 | −0.053 | −76 % | −11.2 % | 0 | 87 · −0.19 | 157 · −0.53 | 153 · −0.16 | 119 · +1.02 |
| + funding guard + dislocation = **TODAY** | **514** | **61 %** | **−0.01** | **−0.17** | **1.00** | **−0.052** | **−75 %** | **−11.2 %** | **0** | 87 · −0.19 | 157 · −0.53 | 151 · −0.16 | 119 · +1.02 |
| sensitivity: G1 STRICT | 510 | 61 % | −0.01 | −0.18 | 0.99 | −0.057 | −76 % | −11.2 % | 0 | | | | |
| sensitivity: G1 LENIENT | 518 | 61 % | −0.00 | −0.16 | 1.00 | −0.051 | −75 % | −12.7 % | 0 | | | | |
| sensitivity: G1 ONE list, cap 50 | 519 | 62 % | +0.01 | −0.15 | 1.01 | −0.040 | −73 % | −11.2 % | 0.10 | | | | |
| TODAY, before WILLY went live (≤ 10-07; days to 10-07) | 474 | 60 % | −0.25 | −0.36 | 0.81 | −0.203 | −75 % | −11.2 % | 0 | | | | 79 · +0.05 |

- **Confidence interval.** Bootstrap over 350 entry days (90 %): today's average is [−0.29, +0.31] %/fill.
- **Through the 4-position book:** 514 of 514 kept, identical to the table. Once the 2025-10-10 cluster is gone, the book never binds.
- **WILLY + HT in one book of 4** (one position per coin; WILLY 0.75 × 5×, HT 0.75 × 8× since DL 717):
  - WILLY keeps all 514.
  - The whole book: 849 fills · 53 % · −0.08 · −0.281 %/day · max DD −96 % · **worst day −18.0 %**. (HT's backtest is the sizing study's today-stack file; HT's own edge question is not this report's.)

## 4. Worst days at today's size (% of the account)

| Set | 1st | 2nd | 3rd | 4th | 5th |
|---|---|---|---|---|---|
| 11-18 file + crash, uncapped | 2025-10-10 **−42.6** (20) | 2025-01-13 −11.2 (3) | 2026-06-23 −7.5 (2) | 2025-10-24 −7.5 (2) | 2025-03-22 −7.5 (2) |
| 11-18 file + crash, through 4 | 2025-10-10 **−27.7** (12) | 2025-01-13 −11.2 | 2026-06-23 −7.5 | 2025-10-24 −7.5 | 2025-03-22 −7.5 |
| **TODAY, uncapped = through 4** | **2025-01-13 −11.2 (3)** | 2026-06-23 −7.5 (2) | 2025-10-24 −7.5 (2) | 2025-03-22 −7.5 (2) | 2025-11-13 −7.5 (2) |
| WILLY + HT book of 4 (HT at 8×) | 2026-02-08 **−18.0** (3) | 2026-11-08 −18.0 (3) | 2026-10-08 −16.6 (4) | 2025-06-10 −15.7 (3) | 2026-04-29 −14.6 (4) |

**2025-10-10 under today's rules** (the file has 20 fills that day; 12 stopped; Σ −46.6 pts = −42.6 % of the account).

How many of the 20 each gate keeps on its own:

| Gate (alone) | Fills kept | Σ kept |
|---|---|---|
| MARKET_CRASH | 20 | −46.6 pts. BTC's daily trend was up, so the crash rule needs a bear market and is off. |
| G1 STRICT / CARRY | 4 | −5.7 pts |
| G1 LENIENT | 6 | −13.9 pts |
| Funding guard | 20 | — |
| Dislocation | 20 | — |

- **Today's stack keeps 4:** ZEN (01:30, before the crash), SQD (Alpha list, rank 13), AIXBT (rank 16) and TIA (rank 19). Together they lose **−5.2 % of the account**, the same through the book.
- At the 21:55 pass, 198 coins qualified (181 non-Alpha, 17 Alpha). The 16 dropped bounce buys ranked 49 to 163 on the non-Alpha list: TAO 110, ATOM 117, POL 156, RUNE 152 and so on.

**Read on sizing** (worst-day budget −20 %):
- WILLY alone: today's worst day of −11.2 % gives **K 1.78 = 8.9×**, against 3.6× before.
- WILLY + HT in one book, HT at 8×: worst day −18.0 % gives **K 1.11 = 5.5×** for the pair at today's settings — the book, not WILLY alone, is the binding worst-day read.
- Structural ceiling: the book holds 4 positions, so 4 stops at once cost 4 × 4.10 × 0.914 ≈ **−15.0 %** before any refill. That alone gives K 1.33 (6.7×) for a full-book stop cluster, if WILLY ever fills all 4 places on one move.
- G1 is a read cap, not a crash guard. It protected 2025-10-10 by accident. A cluster among the top 25 movers, or on the Alpha list, is still possible.

## 5. Kelly (argmax mean log(1 + K·x), x = fill % × 0.914)

| Set | All | 2025-H1 | 2025-H2 | 2026-H1 | 2026-H2 |
|---|---|---|---|---|---|
| 11-18 file + crash | 0 | 0 (92 · −0.08) | 0 (174 · −0.71) | 0 (153 · −0.16) | 7.75 (119 · +1.02) |
| **TODAY** (= through 4) | **0** | 0 (89 · −0.16) | 0 (158 · −0.52) | 0 (151 · −0.16) | 7.75 (119 · +1.02) |

2026-H2's positive Kelly comes from the live weeks. Of its 119 kept fills, 79 fall 07-01 → 10-07 at +0.05, 1 on 10-08 at +1.27, and 39 from 10-09 at +2.96. Those live weeks are the same fills the filters were fitted on.

## 6. What the rebuild changes vs the 11-18 file

- **G1 read list** is the only material gate. It removes 24 fills: Σ −30.9 pts, 25 % WR, 16 of them the 2025-10-10 crash bounce (3 more vs the first run: AKT, JTO, SUSHI were read only after their entry — the look-ahead fix).
  - Average per fill: −0.06 → −0.01.
  - DCR: −0.114 → −0.052 %/day.
  - Worst day: −42.6 / −27.7 → −11.2 %.
  - Half-years: 2025-H2 −0.71 → −0.53; the others are unchanged in sign.
- **MARKET_CRASH** removes 7 (−1.56 each). It never fires in a bull market, so it plays no part on 2025-10-10.
- **Funding guard** removes 2. **Dislocation 0.95** removes 0.
- **The book** binds only on 2025-10-10, and that day is gone on today's stack.
- **Why the 11-18 audit's G1 cut 66 and this one cuts 21.**
  - The audit ranked over a 922-pair universe with no COIN, age or blacklist screen.
  - Checking that here: dropping the eligibility screen raises the cut to 45 (SPLIT), and one list capped at 25 gives 95.
  - The 12-09 machinery used here was checked against the live followed list.
  - Both agree on 2025-10-10: the audit blocked 18 of 22, this rebuild 16 of 20.

## 7. Parity with real fills

Real WILLY fills from 10-09 to 11-17: 86 (WILLY_BACKTEST_WHY fills; today's filters on their own stamps, today's exit on the real entry).
- 24 are kept by today's filters, at **+2.75** at today's exit; 62 are blocked.
- None of the 24 entered during a crash hour.

**Recall of real kept fills: 24 / 24 (100 %)** in the backtest and in today's stack.
- Every real fill in the backtest is on the G1 read list (0 false "unread"), so G1 never removes a trade live actually took.
- The 62 real blocked fills are absent by design, because the file is already filtered. The low all-fills figure (29 %) is that effect, not a miss.

**Price parity of matched kept fills:** real +2.75 vs backtest +2.65; within 0.5 pt 75 % (all 25 matched fills: same sign 96 %).
- The spread is the runner and target fills (live vs 1m path).
- The mean is close, so the backtest prices WILLY's live trades fairly.

**Over the live weeks:** the backtest's own fills number 37 at +3.08, against the real kept fills' 24 at +2.75. These are consistent, unlike HT, where the backtest recalled 73 %.

B28 (11-18 → 12-09, 4 WILLY fills) falls **after** the backtest ends (11-17). There is no overlap, so no parity read is possible.

## 8. Blind spots

- **The rebuild code is gone.** `wsim` / `wsignals` and `sig_all.pkl` are not on disk, so gates are added to the 11-18 rows. Two consequences:
  - The backtest cannot be extended past 2026-11-17.
  - A setup the 11-18 portfolio refused (pair held, slots) is never re-admitted when an earlier fill is removed. How many setups that affects is unknown; it is likely small, because only one pair-held block can be lifted per removed fill.
- **Turnover cap.** The DL 646 Alpha cap fallback and the DL 629 cap wait both make more setups readable live. Setups that were unreadable in the rebuild are not in the file. Their count and P&L are unknown, and the direction is unknown.
- **Dislocation.** Favourable moves > 1 % are allowed live (one-sided since DL 660). The rebuild ended those episodes, so they are not recoverable. The HT study counted about 4 in 2 years.
- **Depth guard.** No order-book history.
- **G1 approximations.**
  - Today's Alpha tags apply to all dates.
  - The flag carry uses rebuild spikes only.
  - The live followed list also holds restart seeds.
  - Every G1 variant gives the same worst day (−11.2 / −12.7) and the same edge (−0.01 … +0.01).
- **Funding guard.** The next settled rate stands in for premiumIndex lastFundingRate.
- **Crash-minute stop fills.** Ticks show stops can cost about 0.33 pt more (WHY H1). That sensitivity is not applied here; it would push the average to about −0.10 (30 % of kept fills are stops) and the worst day to about −12 %.
- **Restarts and re-anchor rate.** The rebuild takes re-anchored entries 1.4× more often than live; the effect is about +0.005 %/fill (WHY H3).
- **Other sleeves in the book.** EXH, DIST and FLATBASE are not in the book replay. Only WILLY alone and WILLY + HT (HT at 8×, DL 717) are; adding them can only make the book's worst day the same or worse.

## 9. Verdict on the operator's question

**The 2-year WILLY backtest, rebuilt on today's full live stack, is 514 fills · 61 % · −0.01 %/fill · PF 1.00 · −0.05 %/day · max DD −75 %.**

| Question | Answer |
|---|---|
| Does the −27.7 % worst day stand? | **No.** It was a 2025-10-10 crash-bounce cluster on coins the live 25-coin read list would not have read. Today's worst day is −11.2 %. |
| Does the ≈ 3.6× cap stand? | **No** for WILLY alone (about 8.9×, or about 6.7× against a full 4-stop cluster). With HT at 8× in the same book of 4, the joint worst day is −18.0 % → about 5.5×. |
| Is there an edge? | **No.** Backtest Kelly is 0 overall and in 3 of 4 half-years. 2026-H2 is positive only through the live window the filters were fitted on (to 10-07: −0.25 %/fill). |

**Effect on sizing:** in the three-limits frame, WILLY's binding limit is no longer the worst day. It becomes the edge question: real fills, in-sample, say yes, and the backtest cross-check says no. On the backtest alone there is nothing to size up. The worst-day finding only removes the reason given for cutting WILLY below 5×.
