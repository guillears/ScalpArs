# DIST order-flow EXIT — DESIGN read (2026-12-12) · 0 survivors · no change, no observe line

Research only; no bot / config / test change. Pre-registration: `reports/DIST_ORDERFLOW_EXIT_2026-12-12_PREREG.md` (thresholds frozen
19:59 UTC by the outcome-blind `--thresholds` step, before any trigger touched a price path). Script: `scripts/DIST_ORDERFLOW_EXIT_2026-12-12.py`.
Survivors frozen: `reports/DIST_ORDERFLOW_EXIT_2026-12-12_SURVIVORS.json` (`"survivors": []`). Data: `reports/DIST_ORDERFLOW_EXIT_2026-12-12_data/` (git-ignored).

## Question
DIST gives back trades that reached ≥ +4 % (squeezes), and every price-based exit loses in the backtest. Does an exit on order flow
turning against the short save the give-backs without cutting the runners? The triggers: T1 = a short-liquidation burst, T2 = the ask side
thinning, T3 = aggressive taker buying. Each is tested armed at +2 % (A2, the primary) and armed from the first minute (A0).

## Sample and coverage
| | count |
|---|---|
| real DIST fills kept on today's filters (TP45_RECHECK, stamps from `scalpars_orders_paper_2026-12-12_18-16-53.csv`) | 18 |
| backtest kept L1 rows 11-18 → 12-11 (B29_DIST_PARITY new_rows) | 16, of which 12 are the same signal as a real fill |
| **DESIGN signals** (union; the real fill wins) | **22** (real 18 + backtest-only 4) |
| priced on futures 1m (0 pending, 0 unpriced) | 22 |
| Route B covered, T1 / T2 (hours loaded entry − 5 min → Exit B exit; book ≥ 80 % of minutes + pre-entry ref) | **19 / 19** — the 3 uncovered (ZIL 11-18, SENT 11-19 04:15, YB 11-19 15:30) opened before the recorder started at 11-19 23:23 |
| Route B covered, T3 (also needs ≥ 30 pre-entry trade minutes) | 18 (ON lacks the pre-entry reference) |
| Route B hours loaded / needed | 379 / 412 (the missing ones are pre-recorder hours and hours after now; no gap inside a covered trade) |

Path groups (my Exit B walk, 1m low before the exit; covered 19): runners to TP 7 · gave back from ≥ +4 % 5 · stopped after +1…+4 % 4 ·
never worked 3. The brief's "6 give-backs" counts SHELL (peak +3.96 % on 1m) — under +4 here.

## Validation (before any number)
- **Futures only:** every path is public fapi 1m (`scout_dist_tp_shadow.fetch_bars`); no spot source is touched.
- **Exit B walk vs booked, 18 real fills:** median |diff| 0.09 pts, max 0.46, **0 sign flips**; identical (max |diff| 0.000) to TP45_RECHECK's `today` column on all 18.
- **Exit B walk vs the backtest's net, 4 backtest-only rows:** median |diff| 0.42, max 0.96, 0 sign flips. The gap is funding: the backtest
  charges it (BABY −0.96, YB −0.66, ZIL −0.17); the scouts' walk does not (stated in the PREREG). SSV matches exactly.
- **Cohort reconciled:** 18 real = the TP45 DIST kept count (asserted in the script); 16 backtest kept = new_rows `kept`; 12 matched within 15 min.

## DESIGN table (Δ = trigger exit − Exit B, % of notional, 1×; Σ over covered signals)
| row | N covered | fired before Exit B | saved (n · Σ) | cut (n · Σ) | **Σ Δ** | Σ Δ w/o best | mean Δ | give-backs saved | runners cut | random-timing Σ Δ (same fires) | p (row) | p (family) | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1_A2 short-liq burst, armed +2 % | 19 | 3 | 0 · 0.00 | 3 · −31.79 | **−31.79** | −31.79 | −1.67 | 0 / 5 | 3 / 7 | −21.87 | 0.987 | 1.00 | ✗ |
| T1_A0 short-liq burst, from minute 1 | 19 | 5 | 1 · +2.86 | 4 · −41.76 | **−38.90** | −41.76 | −2.05 | 0 / 5 | 4 / 7 | −26.44 | 0.982 | 1.00 | ✗ |
| T2_A2 ask side thins, armed +2 % | 19 | 0 | — | — | 0.00 | 0.00 | 0.00 | 0 / 5 | 0 / 7 | — | — | — | ✗ |
| T2_A0 ask side thins | 19 | 0 | — | — | 0.00 | 0.00 | 0.00 | 0 / 5 | 0 / 7 | — | — | — | ✗ |
| T3_A2 taker buying, armed +2 % | 18 | 0 | — | — | 0.00 | 0.00 | 0.00 | 0 / 5 | 0 / 6 | — | — | — | ✗ |
| T3_A0 taker buying | 18 | 0 | — | — | 0.00 | 0.00 | 0.00 | 0 / 5 | 0 / 6 | — | — | — | ✗ |

Pass bar (pre-registered): fired ≥ 5 ∧ Σ Δ > 0 ∧ without the best > 0 ∧ saved ≥ cut ∧ family p ≤ 0.10. **No row passes.**

Sensitivities (never deciding; `design_table_lag1.csv`, `design_table_bookslip.csv`):
| row | act at m + 1 (fired · Σ Δ · saved / cut) | exit slip = recorded book cost to buy $10k (fired · Σ Δ) |
|---|---|---|
| T1_A2 | 4 · −30.59 · 1 / 3 | 3 · −32.01 |
| T1_A0 | 6 · −40.08 · 2 / 4 | 5 · −39.15 |
| T2 / T3 | 0 fires | 0 fires |

## What the run shows
- **T1 fires on runners, not on give-backs.** Short-liquidation bursts ≥ $15.5k in 3 min came early in 3 runners' paths (ON at 45 min,
  CKB at 1 min, BABY at 19 min). In each case it fired inside a sharp short squeeze that then failed: BABY went from −3.3 % our way to
  +3.8 % against us in 3 minutes, ON spiked to +3.9 % against at minute 45. The flow exit closed at or near the squeeze high (BABY −3.6 %
  net) and the trade then ran to TP 10. In this sample a squeeze that prints short liquidations is as likely to be the runner's last
  shake-out as the start of a give-back.
  The single save (A0) is MEME, a trade that never worked (fired at minute 1). **0 of 5 give-backs were saved by any row.**
- **The random-timing comparison is worse for the trigger, not better:** exiting the same fired trades at a random armed minute costs
  −21.9 (A2), the burst timing −31.8. Liquidation bursts mark the shake-outs inside a runner's path, not the squeeze before a stop.
- **T2 and T3 never fired before an Exit B exit.** At the frozen rarity (thinnest 1 % of minutes; buy share in the top 1 % on above-entry
  volume) they fire on 2 and 4 of the DESIGN signals within 24 h — all after the trade had already closed.
- **Descriptive only (not a test; `descriptive_flow_in_trade.csv`):** in the 10 minutes before the stop, the give-backs' ask depth was
  ABOVE its entry value (median ratio 1.21) — the opposite of T2's theory (sellers did not withdraw). Their 5-min taker-buy share was a bit
  higher than the runners' near their exit (median 0.60 vs 0.52), but at a level runners also reach, and on volume below the pre-entry spike
  floor. Two give-backs (MANTRA $33.6k, BB $12.2k) had a liquidation burst only in the last minutes before the stop — too late to act at
  m + 2. This is a post-hoc look at 5 trades; it registers nothing.

## Verdict
**No change, no observe line.** 0 of 6 pre-registered rows pass DESIGN; the survivors file is frozen empty. The only trigger that fires
(T1) cuts runners and does worse than random timing. This agrees with DL 626 / 716: order flow prints on the way, not at the turn. Exit B
stays. The give-back problem remains open with no exit lever found. Price exits (DL 603 / 645 / 728 / 732) and now flow exits (this study)
are both refuted.

## HOLDOUT read point (pre-registered)
The `--holdout` mode reads the HOLDOUT once, at the first of ≥ 30 covered HOLDOUT signals (real DIST fills opened ≥ 2026-12-13 00:00 UTC,
plus any later kept backtest-chain rows via `--extra-rows`) or 2027-01-15 00:00 UTC. It refuses before that (tested: "REFUSED: 0 HOLDOUT signals yet").
With 0 survivors there is nothing to confirm. The read would be descriptive only, so it is not worth running unless a new theory is
pre-registered.

## What it could not do (blind spots)
- **Power:** 19 covered signals, 5 give-backs, 7 runners. A pass would only have been a lead. The fail, though, is not marginal: every fire on a runner was a cut.
- The 3 earliest signals (11-18 / 11-19) are before the recorder. 4 of the 19 covered signals are backtest rows that enter at the 1m open
  after the 15m close (real fills land 10–26 s in).
- **Liquidations** come from a sampled stream (≤ 1 print / symbol / s). The **book** is the top 20 levels as minute means; the full book
  (≤ 40 priority coins) and sub-minute order were not used. A stop and a trigger in the same minute resolve against the trigger (it acts only at a bar open, m + 2).
- **Thresholds** come from pooled quantiles. T3's volume floor (the pre-entry 60-min mean, which includes the spike) is strict, and only
  3,338 of ≈ 27k minutes pass it. A looser floor was not tested: changing it now would be a refit on seen data.
- Funding is not charged, and the recorder's publish lag (Route B is research data, not a live feed) is not modelled.
- The 18 real outcomes were known before the PREREG (disclosed there). Trigger definitions and thresholds did not use them.
