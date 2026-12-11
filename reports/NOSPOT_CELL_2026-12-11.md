# No-spot cell "vol decay ≥ 0.9685 ∧ crowd L/S rising (glA_chg1h ≥ 0)" — four checks (2026-12-11, research only, no bot change)

The cell = EXHAUSTION-trigger shorts on no-spot coins where the last hour's volume is still at its post-spike peak (vd ≥ 0.9685) and
the global account long/short ratio rose over the last hour (the crowd is adding longs), at today's EXH exit (TP 7 / SL min(1.5 × ATR, 6) / 24 h).
How it was found: it is the top REAL 2D cell (12 setups · 75 % · +3.71 %/trade) out of 2,616, read once afterwards on the BACKTEST, where it was never fitted.

## Summary
| check | result | locked-bar item | pass? |
|---|---|---|---|
| BACKTEST HOLDOUT | 483 trades · WR 52.8 % (breakeven 45.5 %) · **+0.90 %/trade** · window CI +0.34 … +1.46 | HOLDOUT CI low > 0 | ✓ |
| Kelly at the 95 % WR floor | HOLDOUT +0.066 · DESIGN −0.025 (60 trades, CI −0.49 … +2.32) | Kelly@floor > 0 | ✓ HOLDOUT / ✗ DESIGN |
| half-years | 6 of 7 positive (only 23-H2, −4.75 on few trades, is negative) | ≥ 4 | ✓ |
| pair concentration | top pair MYX 9 % of net (HOLDOUT 10.5 %, DESIGN LUNA2 23 %) | no pair > 30 % | ✓ |
| 1 · luck test (select on REAL, validate on BT) | p = 0 / 14 circular day shifts · **p = 0.006** over 2,000 day-block permutations (0.0068 counting only picks the backtest can read) | p_fw < 0.05 | ✓ |
| 1 · BACKTEST-only family view | ranks 6 of 2,143 same-family cells on HOLDOUT (t 3.20); family-wise null 95 % = 3.40 → p_fw 0.12 | (context: it was not selected on BT) | ✗ as a BT-only pick |
| 2 · joint short book | DCR 1.66 → 1.80 %/day (no haircut) · 1.74 (30 %) · **1.70 (50 %)**; max DD −64.6 → −66.7 / −67.6 / −68.2 %; worst day unchanged (−42.1 %) | DCR up after the haircut, DD not materially worse | ✓ (DD −3.6 pts at the 50 % haircut) |
| 3 · depth-priced | REAL cell at a $5k plan: 0 skipped, 25 % shrunk, 89 % of planned $ filled, **+3.71 %/trade after the book walk** (+$148 per setup). BACKTEST at $5k: 0 skipped, +0.91 %/trade | depth-priced avg > 0 | ✓ |
| 4 · BTC bear crash | BACKTEST cell **in the crash: 49 trades · +0.09 % (CI −1.67 … +1.87), 3 of 4 episodes positive** vs rest −0.91. Outside the crash: 494 · +0.99 (CI +0.46 … +1.52) | (regime read) | ⚠ about breakeven in the regime we are in now |

**Verdict: SLEEVE CANDIDATE to bring to the operator, with one unresolved weakness.** Every locked-bar item passes on the evidence it was built for.
The weakness: in the current regime (the BTC bear crash), the backtest says the cell only breaks even (+0.09 on 49 trades, 4 episodes).
The REAL +3.71 comes from 12 setups, and they are the same setups the cell was picked on, so they cannot count as validation.
Per the go-live protocol, it would start in paper with ≥ 30 fresh fills on ≥ 8 days after the definition is frozen. A pre-committed tight revert applies (below).

## 1 · Luck test
- **Family:** the same 2,616 REAL 2D cells as NOSPOT_SLEEVE2 (one median / sign split per variable, every pair × 4 quadrants, N ≥ 8). On REAL the observed pick is this cell.
  2,202 of the cells can be read on the backtest. Engine RSI maps to rsi15 (the same 15m RSI14). Cells using RSI-prev, RSI-drop or fill drift cannot be read on the backtest.
- **Null:** REAL outcomes are moved in whole UTC-day blocks (15 days). For each draw I re-picked the best REAL cell and read that cell's BACKTEST HOLDOUT avg and window-clustered t.
  A hit means it validates at least as well as observed (avg ≥ +0.90 and t ≥ 3.19).
  - Circular shifts: 0 of 14 hit, but 14 shifts is too few to resolve p.
  - Permutations: 12 of 2,000 hit, **p = 0.006**. 12 % of picks could not be read on the backtest; counting only readable picks, p = 0.0068.
  - Typical lucky picks: 44 % have a positive BT HOLDOUT avg, but only 8 % have t ≥ 2.
- **BACKTEST-only view:** among the same vars × splits on HOLDOUT (2,143 cells with N ≥ 60), the cell ranks 6th by plain t (3.20) and 5th by clustered t.
  The best is "glA_chg1h ≥ 0 ∧ top-trader position ratio 4 h < 0", the same crowd variable. Under the circular-shift family null (500 shifts), the max t has a 95 % point of 3.40, so p_fw 0.12.
  If someone had mined the backtest for it, it would not stand out. Selected on REAL, it is unlikely to be luck.

## 2 · Joint short book
joint_short_sim machinery: EXH + FB + L4 + DIST, one account, one size 0.609 × equity, book 10, coin lock, margin, no depth cap (see 3). The cell's trades are added at the lowest priority,
and the haircut lowers each cell trade by h × the cell mean.
| config | DCR %/day (one size) | HOLDOUT DCR | max DD | worst day | worst 7 d | trades/day | cell taken / offered · avg taken |
|---|---|---|---|---|---|---|---|
| base | 1.66 | 2.84 | −64.6 % | −42.1 % | −62.0 % | 4.99 | — |
| + cell | 1.80 | 3.16 | −66.7 % | −42.1 % | −64.4 % | 5.37 | 464 / 543 · +0.70 |
| + cell, 30 % haircut | 1.74 | 3.03 | −67.6 % | −42.1 % | −64.8 % | 5.37 | +0.42 |
| + cell, 50 % haircut | 1.70 | 2.94 | −68.2 % | −42.1 % | −65.1 % | 5.37 | +0.24 |

**Clustering (BACKTEST, 543 cell trades over 334 days):**
- Trades per day: mean 1.6, p95 4, max 6. Only 2.8 % of trades share a 15-min window (max 3 in one window).
- Stops per day: p95 3, max 4. Stops in one window: max 2.
- Per-stop cost at the joint one size: 0.609 × (avg stop 5.35 % + ≈ 0.25 % costs) ≈ **3.4 % of equity**.
  - 2 stops in one window: −6.8 %.
  - p95 day (3 stops): −10.2 %.
  - worst day (4 stops): −13.6 %.
- These figures are at the joint study's aggressive one size. Sizing by Kelly at the 0.066 floor would cut them a lot.

## 3 · Depth (live guard: impact mode 0.15 %, thinner of entry / exit side, SHRINK / SKIP, $ floor min(200, 25 % of plan))
**REAL:** Route B at the minute before the signal: full book for 8 of the 12 cell setups, top book for 3, no book for 1 (that one fails open). The fillable $ is where the
average impact vs the best price (cost vs mid minus half the spread) reaches 15 bps. The book walk is re-priced at the filled $ instead of the scout's flat 0.10 %.
| block | plan | full / shrunk / skipped | filled $ share | avg % before → after walk | $ / setup | Σ $ |
|---|---|---|---|---|---|---|
| REAL cell (12) | $5k | 75 / 25 / 0 % | 89 % | +3.71 → +3.71 | +$148 | +$1,779 |
| REAL cell (12) | $10k | 42 / 58 / 0 % | 72 % | +3.71 → +3.68 | +$200 | +$2,395 |
| REAL cell (12) | $25k | 8 / 92 / 0 % | 41 % | +3.71 → +3.67 | +$189 | +$2,271 |
| REAL all 63 (context) | $5k | 87 / 13 / 0 % | 95 % | −0.80 → −0.79 | −$46 | −$2,900 |

Median fillable within 15 bps on these coins is ~$7.8k (cell) and ~$9.2k (all). So capacity is ~$8k per setup, about 1.6 × EXH's recent ~$4.8k plan.
**BACKTEST (proxy):**
- Fillable $:
  - (a) joint_short_sim.depth_of(q5), fitted on 10 live stamps of alt coins.
  - (b) a no-spot re-fit on the 61 REAL Route B reads: fillable ≈ 106 × q5^0.31, correlation 0.50. Its median ($9.2k) is above the live fit ($7.4k) on the same coins.
- Slip: re-priced at the filled $ with the slip model (≥ 0.10 % a side).

| proxy | plan | full / shrunk / skipped | filled $ share | avg % (HOLDOUT) | $ / trade (HOLDOUT) |
|---|---|---|---|---|---|
| live-stamp fit | $5k | 100 / 0 / 0 % | 100 % | +0.90 | +$45 |
| live-stamp fit | $10k | 0 / 100 / 0 % | 75 % | +0.90 | +$69 |
| no-spot re-fit | $5k | 97 / 3 / 0 % | 99.6 % | +0.90 | +$45 |
| no-spot re-fit | $10k | 34 / 66 / 0 % | 83 % | +0.90 | +$84 |
| no-spot re-fit | $25k | 0 / 100 / 0 % | 38 % | +0.90 | +$98 |

The %/trade does not move because the slip model sits at its 0.10 % floor at these sizes. The live guard keeps the walk ≤ 0.15 % by construction, so the depth cost lands on $ capacity, not on %.

## 4 · BTC regime split (BACKTEST, cell vs rest; one episode = one observation)
| regime | cell N · WR · avg · CI | cell episodes (+) | rest N · avg |
|---|---|---|---|
| bear crash (EMA50 < EMA200 ∧ ≤ −20 % from the 30 d high) | 49 · 47 % · **+0.09** · −1.67 … +1.87 | 4 (3 +) | 189 · −0.91 |
| not crash | 494 · 53 % · +0.99 · +0.46 … +1.52 | — (304 days) | 1,967 · −0.33 |
| daily bear (EMA50 < EMA200), all HOLDOUT | 276 · 51 % · +0.71 · −0.07 … +1.46 | 1 run (+) | 1,136 · −0.14 |
| daily bull (EMA50 ≥ EMA200) | 267 · 54 % · +1.13 · +0.44 … +1.84 | 2 runs (2 +) | 1,020 · −0.65 |

**Crash episodes (cell):**
| episode | cell N | cell avg | rest avg |
|---|---|---|---|
| 2025-11-18 → 11-27 | 11 | −2.67 | +0.10 |
| 2025-12-02 | 2 | +0.81 | −3.06 |
| 2026-02-02 → 03-02 | 26 | +0.62 | −0.43 |
| 2026-06-04 → 06-14 | 10 | +1.61 | −2.19 |

Two more episodes had no cell trades.
- **Not a bull-only effect.** It is positive in the daily bear (+0.71, CI just touching 0) and best in the bull (+1.13). Inside the crash it is ≈ 0, though it still beats the rest by ~1 point in 3 of 4 episodes.
- DESIGN is entirely daily-bull (60 trades), so the bear evidence is HOLDOUT only.
- **REAL (12 setups, 9 days, 11 coins, all in the current crash, BTC EMA gap −11 … −2 %):** +3.71 vs −1.86 for the other 51.
  These 12 are the selection sample, so they show the current crash has not contradicted the cell. They cannot show it works in the crash.
  With a 50 % haircut, +3.71 → about +1.9, still far above the backtest crash read of +0.09. Expect the forward crash-era result to sit nearer the backtest.

## Blind spots
- REAL is 12 setups in one crash episode, and they are in-sample.
- The backtest crash sample is 49 trades over 4 episodes.
- DESIGN is 60 trades, all daily-bull.
- The BT depth is a q5 proxy: there is no backtest order book. Its slip model floors at 0.10 %, so a thin-book walk above that is not priced.
- Exit-side walk on REAL is read at the entry minute, not at the stop minute (stops are market orders after a squeeze), so the real exit slip is likely worse.
- REAL is priced at full size with a 0.10 % entry slip.
- vd on REAL is the engine's vol_decay. On the backtest it is the NOSPOT_SLEEVE rebuild (same definition).
- Joint-book sizes are the study's 0.609 one size, not a Kelly size. The joint depth cap model is unusable here (it chokes the compounded book).

## Verdict
**SLEEVE CANDIDATE to bring to the operator (not a ship).**
- It passes the locked bar on HOLDOUT CI, HOLDOUT Kelly, the selection-luck p (0.006), 6 / 7 half-years, pair concentration, joint DCR after a 50 % haircut (+0.04 %/day, DD −3.6 pts) and depth-priced avg.
- Open points for the operator:
  1. In the current BTC crash the backtest is ≈ breakeven (+0.09, 4 episodes).
  2. The backtest-only family p_fw is 0.12, and DESIGN Kelly is < 0.
  3. Capacity is ~$8k per setup at the 0.15 % impact cap.
- Default route per the go-live protocol: freeze the definition (EXH trigger on no-spot coins with every other EXH rule passed, vol_decay ≥ 0.9685, glA 1 h change ≥ 0, today's EXH exit) and run it in paper.
  Read it at ≥ 30 fresh fills on ≥ 8 days, with a pre-committed tight revert: WR ≤ 45 % or avg ≤ 0 at 20 fills → retire.

Files:
- scripts/NOSPOT_CELL_2026-12-11.py
- reports/NOSPOT_CELL_2026-12-11_{luck_picks, joint, depth, crash, crash_episodes}.csv
- reports/NOSPOT_SLEEVE2_2026-12-11_data/{cell_summary.json, cell_depth_real_rows.csv}
