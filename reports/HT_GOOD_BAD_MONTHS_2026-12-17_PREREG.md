# HT — what differs between its winning and losing MONTHS (PRE-REGISTRATION, 2026-12-17)

Written before any outcome is joined to a variable. Research only — no bot / config change. Possible verdicts: an OBSERVE line (operator decides;
a month-level variable can only ever become a SIZE switch, never an entry filter — WINDOW-UNITS rule) or NOTHING.

**Question (operator):** the HT backtest lost in both first halves (2025-H1 −0.81, 2026-H1 −0.79 %/fill) and won in both second halves — "all analysis
done over the good half vs bad half each year?" → "yes pre-register and run it, theory first".

**Prior (not repeated, cited):** DL 693 BTC crash state (armed, entries) · DL 713 breadth / bear-market 2D / coin strength · DL 755 R1 pump
follow-through (runs opposite: monthly corr −0.51), R2 alts vs BTC 7 d, R3 pump frequency — each as an ENTRY filter / switch, 0 / 3 pass, signs flip
DESIGN vs HOLDOUT. **New here:** the unit is the MONTH (≈ 22 months instead of 2 vs 2 half-years), the label is the month's own result, the mechanics
of bad months are decomposed, and coin-level traits are averaged per month next to the market variables.

## Theory — why an HT month would go bad
HT buys a FRENZY coin's re-acceleration (+6 TP / −4 stop / 24 h). A month goes bad when re-accelerations fail more often. Three families:
1. **Market tailwind gone (longs need a rising tide):** BTC 30-day return, BTC under its 30-day high, alt breadth (% of top coins up over 20 d),
   alts vs BTC 7 d (R2). Prediction: bad months = weak BTC / weak breadth / alts lagging.
2. **Pump supply / quality (too many weak pumps):** HT fills per month, pump frequency (R3), pump follow-through (R1, prior: opposite sign).
   Prediction: bad months = more, weaker pumps.
3. **Coin traits at entry (the kind of setup HT takes changes):** monthly mean of dip depth, distance to VWAP, pre-entry volume, close location,
   hours since the spike, entry funding rate. Prediction: bad months = shallower dips / later entries / hotter funding (stated per variable below).

## Data
- Fills: reports/HT_REGIME_2026-12-14_data/ht_signals_g363.csv (363 HT backtest fills on today's stack and exit, DL 755 / 768; 2025-02 → 2026-12),
  net % per fill. Coin traits from reports/HT_FILTER_THEORY_AUDIT_2026-11-28.csv (BACKTEST rows, joined on pair + entry time; unmatched = UNSCORED).
- Market per month: reports/HT_REGIME_2026-12-14_data/monthly.csv (R1, R2, R3, BTC 30 d, BTC vs 30-day high, breadth — values known within the month).
- Months with < 5 fills are excluded from the month-level tests (listed).

## Part A — mechanics (descriptive, never decides)
Good months (avg net > 0) vs bad months: fills per month, WR, avg win, avg loss, share stopped within 1 h, share reaching +3 % before the stop.

## Part B — month-level screen (decides)
Variables (direction fixed: "+" = higher is better for HT):
| family | variable | direction |
|---|---|---|
| 1 | btc30 (BTC 30-day return, %) | + |
| 1 | btc_vs_30dh (BTC under its 30-day high, %) | + (less drawdown better) |
| 1 | breadth | + |
| 1 | R2 alts vs BTC | + |
| 2 | fills per month | − |
| 2 | R3 pump frequency | − |
| 2 | R1 pump follow-through | + (theory; DL 755 found −) |
| 3 | dip (depth of the pre-entry dip, %) | + |
| 3 | vs_vwap (entry vs VWAP, %) | − |
| 3 | pre_vol | + |
| 3 | cloc (close location in the bar) | + |
| 3 | f_rate (entry funding) | − |

Statistic: Spearman ρ between the month's variable (monthly mean) and the month's avg net, sign-adjusted to the stated direction.
Family null: 5,000 permutations of the month results across months → the 95th percentile of the max sign-adjusted ρ over all 12 variables.

**PASS (all):** ① sign-adjusted ρ ≥ the family threshold · ② same sign within 2025 months and within 2026 months separately · ③ fill-level
check: fills in the variable's worst-tercile months average below fills in its best-tercile months, with a month-block bootstrap 90 % CI
of the gap excluding 0 · ④ the real HT fills (Oct–Dec 2026) do not contradict the direction (information; too few months to decide).
Pass → an OBSERVE line (monthly read, frozen cut, operator decides any size use). Else NOTHING — HT's monthly swings are not predictable from
these variables; the answer stays "size HT for a bad stretch" (January review).

## Seasonality (information only)
Month-of-year cannot be validated with 2 years (2 observations per calendar month); its table is shown, never decides.

## Amendment 1 (before any outcome join)
The audit file's `H` is a PRICE (the spike high), not hours since the spike → dropped (12 variables). `r30` / `r60` / `mfe*` / `mae*` / `worked` are post-entry → never used.
