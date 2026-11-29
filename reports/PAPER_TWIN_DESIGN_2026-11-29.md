# Paper twin — design (2026-11-29) — ⛔ SHELVED the same day (operator: "isn't this too much building? maybe we do not even need it"); nothing is built, no bot change

> Shelved: the comparison is done offline from the stamps every live fill already carries + a re-price of the exit (CLAUDE.md GO-LIVE PROTOCOL). Re-open only if that cannot explain a live gap. §5's thresholds are adopted by the GO-LIVE PROTOCOL and judged on the offline re-price; nothing else here is active.

**Goal:** when the bot trades real money, record beside every trade what paper mode would have booked for the same signal, so a bad live result
can be split into "execution is worse than paper" and "the market / the edge is worse". It never trades and never changes a rule.

**Why now:** go-live 11-14 lost −$3,091 on 29 bot fills (≈ 19 % entry + exit slippage and, as an overlapping view, 81 % from momentum, which the last paper batch
had traded once). Paper and live came from different weeks, so the two causes could not be separated. The current sleeves are in the same
position: EXH and DIST have no live fill, HT has one (old exit).

## 1. What one twin is
A row in a new table `paper_twins`: sleeve · pair · side · signal time · the linked real order (or the reason there is none) · planned and paper
notional · entry / exit price and time · close reason · result % · funding · fees · flags. It is created when a LIVE entry passes every filter and
the depth guard, at the moment the order is sent, and it runs to its own exit.

| Piece | Twin uses (the same code paper runs today) | Live runs |
|---|---|---|
| Size | the depth guard's final notional | the same, then the capped order may fill less |
| Entry price | the walked book VWAP the guard already computed (DL 584), no extra read | the real fill |
| Entry fee / funding | paper rules (taker fee, DL 539 accrual) | Binance |
| Take profit | paper rule: the price trades ≥ 1 tick THROUGH the limit, maker fee | a resting limit in a queue, then the safety net |
| Stop / time exit | the sleeve's own pure exit function on the same price ticks, filled at the best bid / ask read at that moment | market order |
| TP and stop levels | computed from the TWIN's entry price | from the real fill |

The exit functions already exist as pure functions (`exhaustion_exit_for`, `distribution_exit_for`, `flatbase_exit_for`,
`frenzy_willy_exit_for`), so the twin cannot drift from paper. Scope: EXH, DIST, HT, WILLY, FLATBASE. Other sleeves are off; a new sleeve joins
only with its exit function.

## 2. Life of a twin
1. **Open:** the live path takes a small in-memory snapshot just before the order is sent (no database, no network, so no delay). After the fill, a
   background task saves the row and links it to the real order.
2. **Live missed or shrunk:** capped order filled nothing or partly, Binance refused, untracked pair → the twin still opens, flagged with the
   reason. (Signals blocked by our own filters or the depth guard have no twin: those are ours, not live-versus-paper.)
3. **Run:** every price tick the twin's exit function is checked after the real trade's checks. A twin outliving its real trade keeps its pair
   subscribed until it closes. Hold limits are the sleeve's own.
4. **Close:** result booked with the paper rules, then the gap is written.
5. **Restart:** open twins are reloaded; the seconds the bot was down are flagged `GAP` and the pair is left out of the verdict if it could have
   touched a level.

## 3. The gap (exact split, adds up)
`gap = live % − twin %` (price, fees, funding all in %, same notional basis) = **entry gap + exit gap + fee gap + funding gap**.
- Entry gap: the real entry versus the twin's, signed so + is better for us.
- Funding and fee gaps: the two booked amounts.
- Exit gap: the rest. If the two closed for different reasons (twin TP, live stop) the row is a **FLIP** and counted separately, because one flip is
  worth about 10–15 points and would drown the rest.
- Size: not in the gap. Shown apart (filled ÷ planned), with the $ effect.

## 4. Where you see it (rule: every new table on every surface)
| Surface | Content |
|---|---|
| Dashboard | "Live vs Paper Twin" per sleeve: live trades · live avg · twin avg · gap · entry / exit / fee / funding · flips · missed or shrunk · status |
| Dashboard, orders list | twin result and gap columns (blank without a twin) |
| Both text reports | the same per-sleeve table |
| Orders CSV | real columns: `twin_entry_price`, `twin_exit_price`, `twin_pnl_pct`, `twin_gap_pct`, `twin_entry_gap_pct`, `twin_exit_gap_pct`, `twin_fee_gap_pct`, `twin_funding_gap_pct`, `twin_close_reason`, `twin_flag`, `twin_status` |
| Decisions CSV | one `TWIN_MISSED` row per trade paper would have made and live did not |
| Scout | one gate per sleeve, alert only |

**Money isolation:** a separate table that no balance, P&L, NAV, investor or performance query reads. A test fails if any of those modules imports it.

## 5. Verdict per sleeve (alert only, judged once at 20 closed pairs without a `GAP` flag)
Two questions, because one flip outweighs twenty small gaps:
| | Rule | Reading |
|---|---|---|
| Same-outcome pairs | mean gap ≥ −0.15 % and the 90 % lower bound ≥ −0.30 % | 🟢 fills match paper |
| | mean < −0.15 % and the upper bound < −0.15 % | 🔴 execution is worse |
| | otherwise | ⚪ more trades |
| Flips (net against us, of 20) | 0–1 | 🟢 one can be luck |
| | 2 | 🟡 look at each one: ≈ 2 × 13 = 26 points = −1.3 % per trade on EXH, more than its backtest average (+0.83 %) |
| | 3 or more | 🔴 live is not the same trade (TP queue, stop slippage) |

Net = flips that helped us count against flips that hurt. The −0.15 % line is 18 % of EXH's backtest average and 15 % of DIST's (+0.98 %). Both
lines are judgement, written before any result and not moved afterwards (the first draft allowed 2 of 20: too loose, corrected 2026-11-29).

🟢 on both = the sleeve may step up in size (you decide). A losing sleeve with small gaps = the market, not live; back to studying it.
**Honest limits:** 20 pairs can miss a small but real difference (how small is computed from the real spread after the first live pairs and printed
in the verdict line). Paper's own exits fill at the best price without walking the book, so on thin
coins the twin can look a bit better than reality; the twin stores the walked exit as a second number so that can be shown apart.

## 6. Self-check in paper (recommended if re-opened)
Today's bot runs the same code for twin and trade, so in PAPER the gap must be ≈ 0. Any gap above 0.02 % on a same-outcome pair is a bug in the
twin. It proves the twin before real money, at no cost. Paper pairs never count in the live verdict.

## 7. Safety, cost and proof
**It never decides anything:** no entry, exit, size or filter reads twin data; it uses no balance and no slot; it never places, changes or cancels an
order. The risk is not exactly zero, so it is limited and measured:

| Part | Cost | Risk | Limit |
|---|---|---|---|
| Before the order | copies a few numbers in memory | very low | no database, no Binance read, nothing awaited |
| Every price tick | simple checks per open twin, AFTER the real trade's check | low (one processor thread) | ≤ 40 twins, only coins already followed |
| Closing a twin | one best-price read | low (request weight) | skipped and flagged when the used weight is high |
| Saving | one write to open, one to close, one for the gap | low | own task and database session, never in a trade's path |
| Following a coin longer | keeps the price feed until the twin closes | very low | the feed uses no request weight |
| A bug in the twin | – | **the real risk** | every step catches its own errors: a failure stops the twin, not the trade |

- Switch `paper_twin_enabled`, default OFF, on the Settings page: off = no twin code runs, at any time, and it never touches an open trade.
- **Proof before live:** ① `entry_order_lag_s` (already stamped on the sleeves' entries) compared for a week OFF and a week ON — slower entries = the
  twin does not go live · ② every twin step timed, the slowest reported, no step in the trade's path above 5 ms, request weight used · ③ failure
  tests: the twin is made to crash at each step and the real trade must open and close exactly as before · ④ two independent reviews.

## 8. Build plan
| Step | What | Check |
|---|---|---|
| A | Table, pure gap / verdict functions, tests | exact split adds up; flips; partial fills; restart |
| B | Open / run / close hooks for the 5 sleeves, off by default | existing tests unchanged; a twin error cannot touch a trade |
| C | Switch on in paper: self-check | gap ≈ 0 on the first 20 trades |
| D | Dashboard, both reports, CSVs, scout, docs | counted on every surface |
| E | Two independent reviews, full tests, your commit word | as every change |

A and B are the work, D is mostly display. If re-opened: needed before the first live trade, and not before. C needs about a week of paper trades.

## 9. Decisions if re-opened
1. OK to this design?
2. Self-check in paper on (recommended)?
3. Verdict thresholds (−0.15 % gap; net flips 0–1 🟢 · 2 🟡 · 3+ 🔴 of 20) as written, or different?
