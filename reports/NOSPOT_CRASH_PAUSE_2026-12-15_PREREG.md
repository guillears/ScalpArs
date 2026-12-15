# NOSPOT_SHORT — pause during the BTC bear crash? (pre-registered 2026-12-15, before any number below the line is computed)

Operator: "NoSpot continues to bring bad trades" → "yes pre-register and run it, theory first".
Prior study check: DL 727 (sleeve build; the crash split was printed there as a caveat: backtest cell in the crash 49 · 47 % · +0.09, CI −1.67 … +1.87, Kelly at the floor −0.20 vs outside 494 · 53 % · +0.99), DL 761 (BTC drawdown × RSI ≥ 60 block, armed 12-14). Never tested before: a crash PAUSE as a rule, on today's stack (after the DL 761 block), against %/day, max DD and the shared book.
The 4 B30 fills (MOG, SKYAI, FIGHT, O) prompted the question; they are in-sample and only reported, never decisive.

## Theory (written first)

A no-spot coin has no spot market to arbitrage the perp against, so its price is set by perp positioning alone.
- **Against shorting in a crash (pause case):** in a BTC crash, shorts are crowded market-wide and funding turns negative. A pumped no-spot coin is the easiest place to squeeze those shorts: no spot sellers cap the move. A BTC relief bounce re-pumps it (the DL 760 mechanism). Prediction if true: inside the crash the cell's stops are more frequent and FASTER (median minutes entry → stop shorter than outside), and the cohort that DL 761 still keeps is still about zero or below.
- **For shorting in a crash (keep case):** in a crash, alts bleed and pumps fail; an exhausted no-spot pump should give back more. Prediction if true: TP rate in the crash ≥ outside, and the crash fills that DL 761 keeps are positive.
- **Already covered:** DL 761 removes the BTC-bounce part (RSI ≥ 60). What remains in the crash may be neutral — then the pause buys nothing but quieter days.

## Data

- Backtest: reports/NOSPOT_SLEEVE2_2026-12-11_data/bt_trades.pkl filtered to today's NOSPOT rule (vd ≥ 0.9685 ∧ glA_chg1h ≥ 0 → 543, the DL 727 cell), net = today's EXH exit after modelled costs.
- Today's stack: remove the DL 761 zone (BTC last closed daily close ≤ −20 % under its 30-day high ∧ BTC closed 5m RSI ≥ 60) — the same reads as DIST_NOSPOT_DD_BTCRSI_2D_2026-12-14.py.
- Crash = the DL 727 definition, `crash` column of bt_trades.pkl (BTC 1d EMA50 < EMA200 ∧ ≤ −20 % under the 30-day high), episodes = `crash_ep`.
- Real: the DL 727 real cohort (real_cohort.pkl, the 12 cell setups — in-sample, picked on them) + the B30 NOSPOT fills (forward, in-sample to this question). DL 761-kept only.
- One size X = nospot_invest_mult × 0.24375 × nospot_lev_mult × 20 (0.609). DCR over every calendar day of the backtest span.

## Rule tested (one, frozen)

**P: NOSPOT takes no entry while the DL 727 crash flag is on.** Information only, never decisive: drawdown ≤ −20 % alone · drawdown ≤ −30 % ∧ EMA bear · EMA50 < EMA200 alone.

## Verdict (a sleeve on/off switch on a market-wide variable: episode units)

PAUSE CANDIDATE (operator decides) only if ALL:
1. Backtest, NOSPOT alone, one size: DCR after ≥ DCR before.
2. Backtest max DD AND worst day both better after.
3. Shared book (scripts/joint_short_sim.py: EXH + FB + L4 + DIST, + NOSPOT lowest priority, slots shared): DCR after ≥ before and max DD not worse.
4. Leave-one-crash-episode-out: 1 and 2 hold in ≥ 3 of the 4 episodes that hold cell fills.
5. Real fills do not contradict it: the real crash-era DL 761-kept cohort is NOT positive with a one-sided 80 % day-block lower bound > 0 (master over backtest).
Else → NO CHANGE: NOSPOT stays on, the DL 727 revert alert reads at 20 fills.
Theory predictions (stop rate, minutes to stop, TP rate, inside vs outside) are reported beside, never decisive.

## Addendum 1 — EXH (operator: "yes run it on EXH too"; written before the EXH run, after the NOSPOT result)

Same rule P (no EXHAUSTION_SHORT entry while BTC 1d EMA50 < EMA200 on the last closed day ∧ the last closed daily close ≤ −20 % under the 30-day high; computed from fapi BTCUSDT 1d) on EXH's backtest: the 1,672 fills kept on today's stack (THEORY6_ADD1 bt_exh, net = `w7`, today's TP 7 exit, as DL 760) minus the DL 760 zone. Episodes = runs of crash days merged over gaps ≤ 4 days.
Theory for EXH: the same squeeze mechanism, but EXH trades coins WITH a spot market (spot sellers can cap a squeeze) → expected weaker than on NOSPOT; DL 759 already watches ≤ −30 % forward.
Legs identical: 1 DCR not worse · 2 max DD and worst day better · 3 shared book (joint_short_sim, its own 11-18 EXH baseline rows paused in the crash) DCR ≥ and max DD not worse · 4 legs 1 + 2 hold leaving out each crash episode in ≥ 75 % of the episodes holding fills · 5 real fills do not contradict: B30 EXH fills on today's stack (B30_TODAY_STACK today_stack.csv, DL 760-kept, + closed EXH fills of the 12-15 export after 12-14 18:00) inside the crash are NOT positive with an 80 % day-block LB > 0.
All 5 → PAUSE CANDIDATE (operator decides; EXH earns most of the book, so a pass is read with the shared-book leg first). Else NO CHANGE.
