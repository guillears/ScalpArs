# HT crowded longs × a second variable — pre-registration (2026-12-20, written before any 2D number was computed)

**Question (operator):** crowding (Binance account long/short ratio at entry, the frozen DL 580 cut: top-trader > 1.19 OR global > 1.0624)
went one way up to 12-10 (not crowded 12 · 83 % vs crowded 18 · 67 %) and the other way after (crowded 8 · 88 % vs not 6 · 17 %).
Is there a second variable that makes crowding mean opposite things, explaining both periods?

**Cohort:** the 44 HT fills of reports/HT_LOSERS (12-20) chat read — master + batch on today's stack (DL 693 crash guard and
the other current blocks applied as in HT_WL_BT2REAL 12-10) and today's exit (+6 / −4 / 24 h; master / B28 re-priced by that study,
fills after 12-10 as traded). Outcome = net % (sign = W / L). The 3 admitted refusals have no ratio → out.

**Theory (written first):**
- T1 market state — in a beaten-down market crowded longs are trapped holders who sell every bounce; in a recovering market they are
  live demand that comes back for the second leg. Variable: BTC off its 30-day high (`entry_btc_off30d_high_pct`, median split).
- T2 the same idea on the day: BTC 24 h return (`entry_btc_1d_ret_pct`, sign).
- T3 the same idea on the 4 h trend: BTC 4 h EMA50 − EMA200 gap (`entry_btc_4h_ema50_200_gap_pct`, sign).
- T4 coin side — crowded longs on a SHALLOW dip = buyers still holding; on a deep dip = they are leaving. `entry_frenzy_willy_dip_pct` (median).
- T5 coin side — crowded longs after a SMALL run = early; after a big run = late. `entry_frenzy_run_pct` (median).
T1–T3 are market-wide → read in DAY units as well (one day = one observation).

**Statistic:** interaction = (crowded − not) in the high half − (crowded − not) in the low half, mean net %. Day-clustered.
**Pass (all):** ① family-wise p < 0.10 over T1–T5 (outcomes shuffled across the 44 fills, max |interaction| over the five, 2,000×) ·
② the same sign of (crowded − not) inside each half in BOTH periods (≤ 12-10 and after) — the 2D must explain the switch, not one period ·
③ every quadrant ≥ 5 fills on ≥ 4 days. A pass is an OBSERVE line at most (44 fills, no backtest: the ratios exist on Binance for
30 days only, so there is no history to test against). **Exploratory only (never a pass):** crowding × every other stamp, its own
shuffled null, reported as a screen.

**Second ask — "bought near the spike high" (NEAR_SPIKE_HIGH, DL 580 line):** describe it, list prior verdicts, read the refused trades
with the blocked-trade pricer, and read the dip depth on the 44 fills. Description only, no new rule from it.

## Addendum 1 — the shallow-dip zone (0.7–1.4 % under the spike high) × a second variable, on the backtest (written before any zone 2D number)
**Ask (operator, 12-20):** "maybe a 2D here, i know 5 is few, but you can use backtest! … we dont want a breakeven bot". Prior (not repeated):
DL 594 / 655 / 662 / 664 / 675 / 678 tested the dip CUT (1D dose, 0 / 0.7 / 1.4), the failed-new-high theory and the funnel. NEW: what
separates the zone's winners from its losers.
**Data:** the 12-10 backtest (reports/HT_WL_BT2REAL_2026-12-10_data/bt_feats.pkl, today's HT stack + exit, crash-kept), zone =
0.7 < `w_dip` ≤ 1.4 → 2025 30 fills, 2026 50 fills (the only zone counts seen so far, plus the 1D buckets). Real check = the 44-fill cohort
+ the 3 admitted refusals whose rebuilt features exist (real_feats.pkl), zone by the same rebuilt / stamped dip.
**Theory (DL 675: zone setups reach a new high more often, then fail just above it — a double top):** a shallow dip pays only when the
buyers are still in control, i.e. it is a pause, not a top.
- Z1 time since the 6 h high (`k_hi_age_h`): a shallow dip long after the high = a flag holding near the top (good); right at the high = the top (bad).
- Z2 5m RSI (`k_rsi`): still overheated at entry = buying the top (bad).
- Z3 last-hour volume vs the 24 h hourly mean (`k_prevol1h`): buying pressure still high = demand present (good) — or exhaustion (bad); two-sided.
- Z4 BTC 1 h return (`b_ret1h`, sign; market-wide → day units too): a falling BTC drags the second leg down.
- Z5 run size (`k_run24`): a shallow dip after a huge run = late (bad).
**Split:** median of the ZONE's 2025 fills (frozen from 2025, applied to 2026 and real); Z4 at 0. **Statistic:** zone-half avg net
(high half − low half). **Pass (all):** ① family-wise p < 0.10 on 2025 (net shuffled inside the zone, max |Δ| over Z1–Z5, 2,000×) ·
② same sign in 2026 · ③ the bad half avg < 0 in both years, each half ≥ 10 fills · ④ the real zone fills do not contradict (same sign or
too few: < 5 per half). A pass → the zone rule candidate is "keep the zone only in the good half" (an entry filter → OBSERVE first per the
locked rules, with its DCR / max DD before → after). Exploratory (never a pass): every backtest feature inside the zone, own shuffled null.

## Addendum 2 — "a shallow dip needs BTC rising" (TAILWIND), reviewed in detail (written 2026-12-20 before any number below; the idea itself is POST-HOC — it came from the Z4 tercile table)
**Theory:** a shallow-dip HT buy (0.7–1.4 % under the spike high) only reaches +6 by breaking the spike high by ~5 %, which needs NEW buyers;
alts follow BTC, so new buyers show up when BTC is rising and stay away when it is flat or falling. Deep dips can reach +6 inside the old range.
**Predictions (each checked, reported whatever the result):** P1 dose — inside the zone the result improves with BTC's 1 h return (fine
buckets, monotone) · P2 zone-specific — the BTC effect is clearly larger in the zone than in deeper dips (interaction, per year) · P3 same
direction on other horizons (BTC 30 min, 4 h) · P4 threshold robustness — cuts +0.05 / +0.10 / +0.15 / +0.20 % all point the same way (no
single cut carries it) · P5 day-clustered bootstrap of the refused cohort · P6 unseen data — the independent 12-14 rebuild (g_priced.pkl,
filt_keep, not crash) fills after 2026-11-17 (outside the 12-10 backtest) + the real fills.
**Frozen candidate:** refuse zone fills unless BTC 1 h return > +0.10 % (cut from the 2-year tercile 0.092, rounded — fitted, disclosed).
**Luck test including the cut search:** outcomes shuffled inside the zone, max |Δ| over the 4 cuts × 3 horizons, 2,000×.
**Filter-candidate bar (locked expectancy bar on the refused cohort, backtest 2 years):** WR below HT's breakeven 40 % · avg < 0 with ≥ 95 %
day-bootstrap confidence · ≥ 8 days · N ≥ 15 · no day ≥ 50 % of the loss · AND family-wise p < 0.10 AND P6 not contradicting. Else → it
stays an OBSERVE line (forward only), next to the DL 799 line.

## Addendum 3 — the shallow-dip filter, theory-driven variants (written 2026-12-20 before any number below)
**Ask (operator):** "review in detail the potential Shallow dip filter … check for variants in backtest master and current … do not make it
fitted but yes focus on theory". **Theory:** HT reaches +6 from a shallow dip only by breaking the spike high again; that needs (a) a real
reset of the spike (sellers flushed), and (b) fresh buyers. A "shallow dip" should therefore be measured against what the coin normally moves
and how far it ran — a 1 % dip is no pull-back on a wild coin or after a 50 % run, and a real one on a calm coin. Variants (each with three cuts
fixed now; the rule REFUSES the fills it names; applied to ALL HT fills, not only 0.7–1.4, since the theory defines "shallow" itself):
- **V1 dip in ATR units** — refuse when dip ÷ 5m ATR % < 0.5 / 0.75 / 1.0 (no pull-back larger than ~one normal 5m bar).
- **V2 retracement of the run** — refuse when dip ÷ the 24 h run (`k_run24`) < 3 % / 5 % / 8 % (the spike barely retraced).
- **V3 headwind** — refuse zone fills (0.7–1.4) when BTC fell over the last hour by more than 0.10 / 0.20 / 0.30 % (noticed in Addendum 2's
  table → POST-HOC, shown, judged on unseen data only).
- **V4 coin vs BTC** — refuse zone fills when the coin's relative strength vs BTC (`rs`) is below its median / bottom tercile / bottom quarter
  (no own buyers to break the high alone); cuts from the 2025 zone.
- **V5 market breadth** — refuse zone fills when breadth bear % (`bear`) > 60 / 70 / 80 (no market tailwind).
**Judged per variant:** HT before → after on the backtest (2025, 2026, both; DCR one size 1.46, max DD, worst day), master and current batch
(new fills: `entry_atr_pct` / `entry_frenzy_run_pct` stamps where the rebuild has none — `entry_frenzy_run_pct` is a different definition,
disclosed; rs not stamped → unscored), the unseen 12-14 rebuild where its columns allow.
**Robust = all three cuts improve the backtest DCR in BOTH years · luck test (net shuffled across all fills; max improvement over 5 variants ×
3 cuts × 2 years-min, 1,000×) p < 0.10 · master + current batch not worse (or too few refused: < 5) · unseen not opposite.** Robust → a
filter candidate on the locked bar (operator decides; OBSERVE first per the locked rules). Not robust → reported, nothing built.
